// State estimator for any floating-base humanoid: pose, velocity, command delay and calibration from joint encoders,
// one IMU on the floating base and the targets sent so far. The model and mjData are private to this episode.
#include <mujoco/mujoco.h>
#include "robot.h"

#define FOR(i, n) for (int i = 0; i < (n); i++)
#define REVERSE(i, n) for (int i = (n); i--;)
#define DT .005
#define SQUARE(x) ((x) * (x))
#define SAVED_STATE (mjSTATE_QPOS | mjSTATE_QVEL | mjSTATE_WARMSTART)

// One contiguous row of 10 + 2 NJ doubles from the Python wrapper.
typedef double Vec3[3];
typedef struct {
    Vec3 gyro, accel;
    double quat[4], position[NJ], rate[NJ];
} Sample;

// Tangent-state covariance. The V position errors use three rotation coordinates.
// OUTPUTS counts the V rates and three IMU velocities predicted together.
enum {
    NV = V, // velocity block, following V pose coordinates
    NQ = V + 1,
    OUTPUTS = V + 3,
    COM = 2 * V,          // torso center-of-mass displacement in body coordinates
    FRICTION = 2 * V + 3, // log of the foot coefficient relative to 0.6
    BIAS = 2 * V + 4,
    MODES = 6,
    IMU = BIAS + MODES, // three auxiliary site velocities
    SIZE = (IMU + 3 + 7) / 8 * 8
};

typedef float Row[SIZE];
#define VELOCITY_VARIANCE(i) P[NV + i][NV + i]
typedef struct {
    Row P[SIZE];
    double loss[11];        // relative cumulative costs for delays 0 through 10 ticks
    double com[3], bias[MODES + 1]; // bias[0] is always zero
    double half_yaw, drift, last_quat[4], log_friction;
    int lag, issued_at[8], applied, jitter;
    double first_rate[NJ];
    int age;
} Filter;

// Covariance and corrections are floats. MuJoCo state and dynamics are doubles.
static inline void add_row(int width, float *restrict dest, float *src, float scale) {
    FOR (i, width)
        dest[i] += scale * src[i];
}

// Apply the factored inverse effective inertia to every right-hand side.
// Only the first NV rows need solving. The three IMU rows pass through.
static void solve(double factor[NV][NV], int width, float rhs[restrict][width]) {
    REVERSE (i, NV) {
        FOR (j, i) {
            if (factor[i][j])
                add_row(width, rhs[j], rhs[i], factor[i][j]);
        }
        FOR (k, width)
            rhs[i][k] *= (float)factor[i][i];
    }
    FOR (i, NV) {
        FOR (j, i) {
            if (factor[i][j])
                add_row(width, rhs[i], rhs[j], factor[i][j]);
        }
    }
}

// Hip and ankle errors share two modes per side. Each knee has its own.
#define mode(j) (R->bias[j])

// The accelerometer and rotation updates depend on several state variables.
static void up(Row *P, float *delta, float *row, float residual, float variance) {
    Row projected = {0};
    FOR (j, SIZE)
        if (row[j]) {
            add_row(SIZE, projected, P[j], row[j]);
            residual -= delta[j] * row[j];
        }
    FOR (j, SIZE)
        variance += projected[j] * row[j];
    float precision = 1 / fmaxf(1e-10f, variance);
    add_row(SIZE, delta, projected, residual * precision);
    FOR (j, SIZE)
        add_row(SIZE, P[j], projected, -projected[j] * precision);
}

// Direct readings select one coordinate each. Defer covariance writes for
// four readings (fewer at the end), correcting the next column with all earlier innovations.
__attribute__((optimize("no-associative-math"))) static void observe(Row *restrict P, float *delta, int index, float z, float variance,
                    Row *restrict projections, int rank, int flush) {
    Row *gain = projections + 4;
    float *u = projections[rank];
    FOR (j, SIZE)
        u[j] = j < index ? P[j][index] : P[index][j];
    FOR (k, rank) {
        FOR (j, index)
            u[j] -= projections[k][index] * gain[k][j];
        for (int j = index; j < SIZE; j++)
            u[j] -= gain[k][index] * projections[k][j];
    }
    float precision = 1 / fmaxf(1e-10f, variance + u[index]);
    float residual = z - delta[index], increment = residual * precision;
    add_row(SIZE, delta, u, increment);
    FOR (j, SIZE)
        gain[rank][j] = precision * u[j];
    if (flush)
        FOR (j, SIZE)
            for (int t = j & ~7; t < SIZE; t++) {
                float x = P[j][t];
                FOR (k, rank + 1)
                    x -= gain[k][j] * projections[k][t];
                P[j][t] = x;
            }
}

// Each row spans 5 ms. end_tick is exclusive, and targets contains all issued commands
// in encoder coordinates. GCC nested functions capture this call's model and each trial's initial state.
_Static_assert(sizeof(Sample) == (10 + 2 * NJ) * sizeof(double), "sensor layout");
size_t filter_size(void) { return sizeof(Filter); }
int f(mjModel *model, mjData *state, Body R, Filter *filter, Sample *sample,
      double targets[][NJ], int end_tick, int count, int issued) {
    double *qvel = state->qvel, *qpos = state->qpos, *orientation = qpos + 3,
           *arm = model->site_pos + 3 * R->imu, *last_quat = filter->last_quat, *loss = filter->loss;
    Row *P = filter->P;
    int *issued_at = filter->issued_at;

    // Start from the robot's full torque limit before every trial so that the taper
    // of the motor's curve cannot accumulate. (Reading the limit back from the model
    // recovers it only when one of the two bounds is left untouched, which is not
    // the case with a braking limit.) Without a braking limit only the bound in the
    // direction of motion falls.
    void lim(double *velocity) {
        FOR (i, NJ) {
            double *range = model->actuator_forcerange + 2 * i, effort = R->effort[i], speed = velocity[i + 6];
            *range = -effort;
            range[1] = effort;
            double share = fmax(0, fmin(1, R->taper[i] * (1 - fabs(speed) / R->speed[i])));
            if (R->brake_limited)
                *range *= share, range[1] *= share;
            else
                range[speed > 0] *= share;
        }
    }

    // An eight-entry ring covers the lag search at four or more ticks per command.
    // After a missed decision, approximate the previous command's arrival from the
    // packet length. This sets a persistent flag for less regular timing.
    issued_at[issued % 8] = end_tick;
    if (issued && count > 4) {
        issued_at[(issued - 1) % 8] = end_tick - 3;
        filter->jitter = 1;
    }

    void align_yaw(double *out, double angle) {
        mju_mulQuat(out, (double[4]){cos(angle), 0, 0, sin(angle)}, sample->quat);
    }

    // Start from the preview supplied by reset. Estimate half the yaw discrepancy
    // from the relative quaternion and refine it with the horizontal gyro direction.
    // The 7.7 term keeps slow spins from giving a large heading correction.
    if (!issued) {
        model->opt.jacobian = mjJAC_SPARSE;
        model->opt.iterations = 5;
        model->opt.ls_iterations = 8;
        model->opt.disableflags |= mjDSBL_ISLAND | mjDSBL_FRICTIONLOSS;
        double difference[4], preview_spin[3], measured[4];
        mju_rotVecQuat(preview_spin, qvel + 3, orientation);
        mju_negQuat(measured, sample->quat);
        mju_mulQuat(difference, orientation, measured);
        filter->half_yaw = atan2(difference[3], *difference);
        align_yaw(orientation, filter->half_yaw);
        mju_rotVecQuat(measured, sample->gyro, orientation);
        filter->half_yaw +=
            .5 * atan2(preview_spin[1] * measured[0] - preview_spin[0] * measured[1],
                       7.7 + preview_spin[0] * measured[0] + preview_spin[1] * measured[1]);
        align_yaw(orientation, filter->half_yaw);
        mju_copy(last_quat, sample->quat, 4);
        FOR (i, 3)
            qvel[3 + i] += .9 * (sample->gyro[i] - qvel[3 + i]);
        FOR (i, NJ) {
            qpos[7 + i] += .99 * (sample->position[i] - qpos[7 + i]);
            qvel[6 + i] += .02 * (sample->rate[i] - qvel[6 + i]);
        }
        FOR (i, NV) {
            P[i][i] = SQUARE(i / 3 == 1 ? .028 : .006);
            VELOCITY_VARIANCE(i) = SQUARE(i < 2 ? .17 : i == 2 ? .075 : i < 6 ? .11 : .04);
        }
        FOR (j, 3)
            P[COM + j][COM + j] = SQUARE(j ? .027 : .014);
        FOR (j, MODES)
            P[BIAS + j][BIAS + j] = SQUARE(j % 3 == 2 ? .003 : .00212);
        mju_copy(filter->first_rate, sample->rate, NJ);
        FOR (i, 11)
            loss[i] = (11 - i) / 66.;
        filter->lag = 3;
        return 4;
    }

    // Refine the initial state only on a complete, contiguous first packet.
    // The first significant joint-rate change dates the initial command.
    if (issued==1) {
        double gravity[3];
        mju_rotVecQuat(gravity,(double[]){0,0,9.81},
                       (double[]){last_quat[0],-last_quat[1],-last_quat[2],-last_quat[3]});
        int a=0;
        // The rates of the driven joints. Their noise grows as the root of their number.
        for (; a < count; a++) {
            double change = 0;
            FOR (k, U) change += SQUARE(sample[a].rate[R->motor[k]] - filter->first_rate[R->motor[k]]);
            if (change >= SQUARE(3.35) * U / 29. || mju_dist3(sample[a].accel, gravity) >= 1.7) break;
        }
        if (a<count && a<=3) {
            filter->age=a;
            sample+=a;
            count-=a;
        }
    }
    end_tick-=filter->age;
    if (issued == 1 && end_tick == count && count <= 4) {
        // Each encoder reading estimates its starting angle after subtracting the integrated rates.
        FOR (j, NJ) {
            double displacement = 0, sum = 0;
            FOR (k, count) {
                displacement += DT * sample[k].rate[j];
                sum += sample[k].position[j] - displacement - qpos[7 + j];
            }
            qpos[7 + j] += sum / (count + 1);
        }
    }

    // Site speed is base translation plus the velocity of the rotating lever arm.
    // With an accelerometer reading this also predicts the velocity one tick later
    // by integrating specific force in the body frame, then subtracting gravity.
    // Optional Jacobian columns cover translation, small rotations and angular rate.
    void imu_velocity(double *world, Row *jac, double *accel) {
        Vec3 local;
        mju_cross(local, qvel + 3, arm);
        if (accel)
            mju_addToScl3(local, accel, DT);
        mju_rotVecQuat(world, local, orientation);
        mju_addTo3(world, qvel);
        if (accel)
            world[2] -= DT * 9.81;
        if (jac) {
            FOR (i, 3) {
                Vec3 axis = {0}, cross, derivative;
                axis[i] = jac[i][NV + i] = 1;
                FOR (j, 2) {
                    mju_cross(cross, axis, j ? arm : local);
                    mju_rotVecQuat(derivative, cross, orientation);
                    FOR (k, 3)
                        jac[k][NV * j + i + 3] = derivative[k];
                }
            }
        }
    }

    // Advance every physical sample, including any extra rows after a late call.
    // Snapshot layout is qpos, qvel, then the solver's warm-start values.
    for (int tick = end_tick - count; tick < end_tick; tick++, sample++) {
        double saved[NQ + 2 * NV];
        mj_getState(model, state, saved, SAVED_STATE);
        Row transition[OUTPUTS] = {0}, imu_jac[3] = {0}, delta = {0};
        Vec3 inertial, predicted, rotation_error;
        imu_velocity(inertial, transition + NV, sample->accel);
        // Delays differing by several ticks often install the same target.
        // At most four consecutive commands cover any ten-tick interval.
        int which[11], oldest = issued - 1;
        FOR (i, 11) {
            while (oldest && issued_at[oldest % 8] + i > tick) oldest--;
            which[i] = oldest;
        }
        if ((unsigned)filter->lag > 10) return -1;
        int center = which[filter->lag];
        if (which[0] - oldest > 3) return -1;
        lim(qvel);
        mju_copy(state->ctrl, targets[center], NJ);
        // Resolve small bearing drag as a bounded applied effort. Leave
        // the support and stop constraints in the full contact solve.
        FOR (j, NJ) {
            int i = j + 6;
            double v = state->qvel[i], bearing = model->dof_frictionloss[i];
            state->qfrc_applied[i] = -(bearing) * v / sqrt(v*v + .25);
        }
        mj_step(model, state);
        imu_velocity(predicted, imu_jac, 0);
        Vec3 velocity_error;
        mju_sub3(velocity_error, inertial, predicted);
        // Approximate clearance under the lowest capsule. A sudden horizontal
        // mismatch increases velocity uncertainty during impacts.
        double gap = .3;
        FOR (j, model->ngeom) {
            if (!j || !model->geom_contype[j]) continue;
            double *size = model->geom_size + 3 * j;
            gap = fmin(gap, state->geom_xpos[3 * j + 2] - *size -
                                fabs(state->geom_xmat[j * 9 + 8]) * size[1]);
        }
        double vertical_error = inertial[2] - predicted[2];
        double shock =
            SQUARE(predicted[0] - inertial[0]) + SQUARE(predicted[1] - inertial[1]) > .06 ? .13 : 0;
        double mismatch = mju_dist3(predicted, inertial);

        // Wait 100 ms before adapting foot friction. Then allow a slow random walk.
        if (tick == 20)
            P[FRICTION][FRICTION] = .0961;
        if (tick >= 20)
            P[FRICTION][FRICTION] += 2e-6;

        // Linearize one tick of implicit dynamics about the winning prediction.
        // Damping augments effective inertia even at saturation. A saturated drive
        // contributes no gain derivative. The speed-dependent bound is held fixed.
        {
            float impulse[NV][4] = {0};
            double mass[NV][NV];
            mj_fullM(model, state, *mass);
            FOR (j, NJ) {
                int dof = j + 6;
                double damping = -DT * model->actuator_biasprm[10 * j + 2],
                       force = state->actuator_force[j],
                       *range = model->actuator_forcerange + 2 * j;
                double *b = model->actuator_biasprm + 10 * j;
                for (int c = oldest; c <= which[0]; c++) {
                    if (c == center) continue;
                    double u = b[0] + b[1] * (state->actuator_length[j] - targets[c][j])
                               + b[2] * state->actuator_velocity[j];
                    impulse[dof][c % 4] = DT * (mju_clip(u, *range, range[1]) - force);
                }
                mass[dof][dof] += damping;
                if (force <= *range + .001 || force >= range[1] - .001)
                    continue;
                transition[dof][dof] = -DT * model->actuator_gainprm[j * 10];
                transition[dof][NV + dof] = -damping;
                if (mode(j))
                    transition[dof][FRICTION + mode(j)] = transition[dof][dof];
            }

            // For each local shift of the torso's COM, map the change in
            // inertial force and torque to generalized coordinates.
            int torso = R->torso;
            double acceleration[6], velocity[6];
            mj_rnePostConstraint(model, state);
            mj_objectAcceleration(model, state, mjOBJ_BODY, torso, acceleration, 0);
            mj_objectVelocity(model, state, mjOBJ_BODY, torso, velocity, 0);
            FOR (axis, 3) {
                Vec3 basis, cross, force, torque;
                double generalized[NV] = {0};
                FOR (i, 3)
                    basis[i] = state->xmat[9 * torso + 3 * i + axis];
                mju_cross(cross, velocity, basis);
                mju_cross(force, velocity, cross);
                mju_cross(cross, acceleration, basis);
                mju_addTo3(force, cross);
                mju_cross(torque, basis, acceleration + 3);
                mj_applyFT(model, state, force, torque, state->xipos + 3 * torso, torso, generalized);
                FOR (i, NV)
                    transition[i][COM + axis] = -DT * model->body_mass[torso] * generalized[i];
            }

            // A small unexplained velocity change near support can be a ground impulse.
            // For each support near the floor, map three possible impulses into rate space.
            // Save these directions for a low-rank addition to process covariance.
            double noise[6][NV];
            int directions = 0;
            if (mismatch > .004 && !shock) {
                double factor[NV][NV];
                mju_copy(*factor, *mass, NV * NV);
                mju_cholFactor(*factor, NV, 1e-8);
                FOR (j, 2) {
                    int foot = R->foot[j];
                    // The support moves toward the lower edge of a tilted sole.
                    double *rotation = state->xmat + 9 * foot, point[3], jac[3][NV];
                    mju_mulMatVec3(point, rotation,
                                   (Vec3){.5 * (R->x0 + R->x1) - .47 * (R->x1 - R->x0) * mju_clip(45 * rotation[6], -1, 1),
                                               -.773 * R->hw * mju_clip(45 * rotation[7], -1, 1), -R->depth});
                    mju_addTo3(point, state->xpos + 3 * foot);
                    if (point[2] > .0045 * R->len)
                        continue;
                    mj_jac(model, state, *jac, 0, point, foot);
                    FOR (i, 3) {
                        mju_cholSolve(noise[directions], *factor, jac[i], NV);
                        FOR (k, NV)
                            noise[directions][k] *= (i == 2 ? 10 : 5) * mismatch;
                        directions++;
                    }
                }
            }

            // Approximate the response of active constraints using dense Jacobians.
            // Opposite edges of the same friction pyramid share a normal and have
            // opposing tangents. Averaging them isolates the normal stiffness. Their
            // difference drives the log-friction derivative at priority geometries.
            // Expand the sparse contact rows for the selected prediction.
            int rows = state->nefc;
            double contacts[rows * NV + 1];
            mju_sparse2dense(contacts, state->efc_J, rows, NV, state->efc_J_rownnz,
                             state->efc_J_rowadr, state->efc_J_colind);
            FOR (constraint, state->nefc) {
                if (state->efc_state[constraint] == mjCNSTRSTATE_QUADRATIC) {
                    double *jac = contacts + constraint * NV,
                           *kbip = state->efc_KBIP + constraint * 4, *peer = jac;
                    if (state->efc_type[constraint] == mjCNSTR_CONTACT_PYRAMIDAL) {
                        mjContact *contact = state->contact + state->efc_id[constraint];
                        int first = contact->efc_address,
                            opposite = first + ((constraint - first) ^ 1);
                        peer = contacts + opposite * NV;
                        int *priority = model->geom_priority;
                        if (priority[contact->geom[0]] || priority[contact->geom[1]]) {
                            double force = state->efc_force[constraint],
                                   relative = kbip[1] * (state->efc_vel[constraint] -
                                                         state->efc_vel[opposite]);
                            FOR (i, NV)
                                relative += (jac[i] - peer[i]) * state->qacc[i];
                            double mu2 = SQUARE(*contact->friction);
                            double derivative = -2 * (1 + mu2 / (1 + mu2)) * force -
                                                .5 * state->efc_D[constraint] * relative;
                            FOR (i, NV) {
                                transition[i][FRICTION] +=
                                    DT * (.5 * (jac[i] - peer[i]) * force + jac[i] * derivative);
                            }
                        }
                    }
                    FOR (i, NV) {
                        if (jac[i]) {
                            double weight = state->efc_D[constraint] * jac[i];
                            FOR (j, NV) {
                                mass[i][j] += weight * jac[j];
                                transition[i][j] -=
                                    DT * weight * kbip[0] * kbip[2] * (jac[j] + peer[j]) * .5;
                                transition[i][NV + j] -= DT * weight * kbip[1] * jac[j];
                            }
                        }
                    }
                }
            }

            // A measured joint angle includes its bias. Subtract the physical-angle
            // derivative when converting to bias coordinates. The one-based mode id
            // makes FRICTION + id equal to BIAS + id - 1.
            FOR (j, NJ) {
                if (mode(j)) {
                    FOR (i, NV)
                        transition[i][FRICTION + mode(j)] -= transition[i][6 + j];
                }
            }

            // Reverse elimination stores inverse pivots and negative multipliers in
            // the lower triangle. Reuse the factor for both covariance products.
            REVERSE (i, NV) {
                mass[i][i] = 1 / mass[i][i];
                REVERSE (j, i) {
                    if (mass[i][j]) {
                        double multiplier = -mass[i][j] * mass[i][i];
                        FOR (k, j + 1)
                            mass[j][k] += multiplier * mass[i][k];
                        mass[i][j] = multiplier;
                    }
                }
            }

            solve(mass, 4, impulse);
            // Score once per distinct command using the joint rates and
            // world IMU velocity, including the gyro's rotating lever arm.
            int winner = 0;
            double score[11], cost = 0, best = 1e30;
            FOR (i, 11) {
                if (!i || which[i] != which[i - 1]) {
                    int col = which[i] % 4;
                    double v = 0;
                    FOR (k, 3) {
                        double e = velocity_error[k];
                        FOR (j, 6)
                            e -= imu_jac[k][NV + j] * impulse[j][col];
                        v += e * e;
                    }
                    cost = log1p(3e4 * v);
                    for (int j = 6; j < NV; j++)
                        cost += log1p(2 * SQUARE(qvel[j] + impulse[j][col] - sample->rate[j - 6]));
                }
                score[i] = cost;
                best = fmin(best, cost);
            }
            // A noisy timing link can move at each command. Estimate its
            // distribution without freezing out neighboring delays.
            double sum = 0, mean = 0;
            FOR (i, 11) {
                score[i] = (loss[i] + 1e-5) * (.005 + exp(1.2 * (best - score[i])));
                sum += score[i];
                if (score[i] > score[winner]) winner = i;
            }
            FOR (i, 11) {
                loss[i] += (score[i] / sum - loss[i]) * (6. / (6 + tick));
                mean += i * loss[i];
            }
            filter->lag = loss[winner] > .7 ? winner : (int)(mju_clip(mean, 0, 10) + .5);

            if (which[winner] != center) {
                double dv[NV];
                FOR (j, NV)
                    dv[j] = impulse[j][which[winner] % 4];
                mju_copy(state->ctrl, targets[which[winner]], NJ);
                mju_addTo(qvel, dv, NV);
                mj_integratePos(model, qpos, dv, DT);
                imu_velocity(predicted, imu_jac, 0);
                mju_sub3(velocity_error, inertial, predicted);
                vertical_error = velocity_error[2];
                mismatch = mju_norm3(velocity_error);
                shock = mju_dot(velocity_error, velocity_error, 2) > .06 ? .13 : 0;
            }
            // Form cross_cov = F P and output_cov = F P F^T for the changed rows.
            // F applies inverse effective inertia to the rate increments and adds
            // the identity on old rates. Its final three rows predict IMU velocity.
            Row cross_cov[OUTPUTS] = {0};
            float output_cov[OUTPUTS][OUTPUTS];
            FOR (i, OUTPUTS) {
                FOR (k, IMU) {
                    if (transition[i][k])
                        add_row(SIZE, cross_cov[i], P[k], transition[i][k]);
                }
            }
            solve(mass, SIZE, cross_cov);
            FOR (i, NV)
                add_row(SIZE, cross_cov[i], P[NV + i], 1);
            FOR (i, OUTPUTS) {
                FOR (j, OUTPUTS) {
                    float sum = 0;
                    FOR (k, SIZE)
                        sum += transition[i][k] * cross_cov[j][k];
                    output_cov[i][j] = sum;
                }
            }
            solve(mass, OUTPUTS, output_cov);
            FOR (i, NV)
                FOR (j, OUTPUTS)
                    output_cov[i][j] += cross_cov[j][NV + i];
            FOR (i, OUTPUTS) {
                int index = i < NV ? NV + i : IMU + i - NV;
                FOR (j, IMU) {
                    if (j < NV || j >= COM)
                        P[index][j] = P[j][index] = cross_cov[i][j];
                }
                FOR (j, OUTPUTS)
                    P[index][j < NV ? NV + j : IMU + j - NV] = output_cov[i][j];
            }

            // Add process noise for acceleration, impacts and possible support impulses.
            FOR (i, NV) {
                VELOCITY_VARIANCE(i) += SQUARE((i < 3    ? .0014
                                             : i < 6  ? .013
                                             : R->kind[i - 6] == LEG ? .028
                                                      : .012) +
                                            .08 * fabs(qvel[i] - saved[NQ + i]));
                if (i < 2)
                    VELOCITY_VARIANCE(i) += shock;
                FOR (direction, directions)
                    FOR (j, NV)
                        P[NV + i][NV + j] += noise[direction][i] * noise[direction][j];
            }

            // Integrate velocity uncertainty into pose on both sides and restore symmetry.
            FOR (i, NV)
                add_row(SIZE, P[i], P[NV + i], DT);
            FOR (i, SIZE)
                FOR (j, NV)
                    P[i][j] += DT * P[i][NV + j];
            FOR (i, SIZE)
                FOR (j, i)
                    P[i][j] = P[j][i] = .5f * (P[i][j] + P[j][i]);
        }

        // Inflate uncertainty further when the measured motion disagrees with the model.
        double rate_error = 0;
        FOR (i, NJ)
            rate_error += SQUARE(qvel[i + 6] - sample->rate[i]);
        FOR (i, NV) {
            VELOCITY_VARIANCE(i) += SQUARE((i < 3 ? .42 : i < 6 ? 2.4 : 4) * mismatch);
            if (rate_error > 5.2 * NJ / 31. || shock)
                VELOCITY_VARIANCE(i) += i < 3 ? .0001 : i < 6 ? .004 : .08;
        }

        // Constrain the predicted site speed to the accelerometer-integrated speed.
        // The auxiliary IMU columns preserve correlation with the previous state.
        FOR (i, 3) {
            imu_jac[i][IMU + i] = -1;
            up(P, delta, imu_jac[i], inertial[i] - predicted[i], 1.1e-6);
        }

        // Track heading drift relative to gyro integration. Reuse predicted as a
        // world-frame rotation error here. Feed horizontal error back slowly and
        // reserve the vertical component for the heading correction.
        mju_quatIntegrate(last_quat, sample->gyro, DT);
        mju_subQuat(rotation_error, sample->quat, last_quat);
        mju_rotVecQuat(predicted, rotation_error, last_quat);
        filter->drift += .045 * (predicted[2] * tick / (tick + 195.) - filter->drift);
        predicted[2] = 0;
        double corrected[4] = {1};
        mju_quatIntegrate(corrected, predicted, .021);
        mju_mulQuat(last_quat, corrected, last_quat);
        align_yaw(corrected, filter->half_yaw - .5 * filter->drift);

        // Fuse the well-observed combination of local rotation errors first,
        // then apply weaker direct rotation, angular-rate and encoder observations.
        mju_subQuat(rotation_error, corrected, orientation);
        double rotation[9];
        mju_quat2Mat(rotation, orientation);
        double length = hypot(rotation[7], rotation[8]) + 1e-7, sine = rotation[7] / length,
               cosine = rotation[8] / length;
        up(P, delta, (Row){[4] = sine, cosine},
           rotation_error[1] * sine + rotation_error[2] * cosine, 7.06e-6);
        // The transition matrix is free to hold temporary observation rows.
        FOR (i, NJ + 3) {
            int j = i - 3, rank = 2 * (i % 2);
            double angle = i < 3 ? rotation_error[i] : sample->position[j] - qpos[i + 4] - filter->bias[mode(j)];
            double speed = (i < 3 ? sample->gyro[i] : sample->rate[j]) - qvel[i + 3];
            observe(P, delta, i + 3, angle, i < 3 ? .00084 : .0000333, transition, rank, 0);
            observe(P, delta, NV + i + 3, speed, i < 3 ? .01333 : .08333, transition, rank + 1, rank == 2 || i == NJ + 2);
        }
        FOR (i, SIZE)
            FOR (j, i)
                P[i][j] = P[j][i];

        // Inject the correction into the private state. Remove encoder bias from
        // physical angles and apply the corresponding actuator offset to future targets.
        double dx[NV];
        FOR (i, NV) {
            dx[i] = delta[i];
            qvel[i] += delta[NV + i];
        }
        FOR (i, MODES)
            filter->bias[i + 1] += delta[BIAS + i];
        FOR (j, NJ) {
            if (mode(j)) {
                dx[j + 6] -= delta[FRICTION + mode(j)];
                model->actuator_biasprm[10 * j] =
                    -filter->bias[mode(j)] * model->actuator_gainprm[10 * j];
            }
        }
        mj_integratePos(model, qpos, dx, 1);

        // An upward acceleration with a predicted air gap suggests missed support.
        // Lower the estimate conservatively to let the next prediction make contact.
        if (gap > 0 && vertical_error > .016 + gap) {
            double correction = fmin(gap, .06);
            qpos[2] -= .7 * correction;
            qvel[2] -= .015 * correction / DT;
        }

        // Update the private model, limiting both friction increments and total shift.
        filter->log_friction =
            mju_clip(filter->log_friction + mju_clip(delta[FRICTION], -.07, .07), -.7, .7);
        FOR (i, model->ngeom) {
            if (model->geom_priority[i])
                model->geom_friction[3 * i] = .6 * exp(filter->log_friction);
        }
        FOR (i, 3) {
            double offset = mju_clip(filter->com[i] + delta[COM + i], -.12, .12);
            model->body_ipos[3 * R->torso + i] += offset - filter->com[i];
            filter->com[i] = offset;
        }

    }

    // Search up to ten ticks to accommodate compute time. Report the full lag.
    // Four low bits give delay, two more the age, then one for torque reserve.
    return filter->lag + 16 * filter->age + 64 * (loss[0] + loss[1] < .05);
}
