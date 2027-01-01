// T2 pose, delay and calibration from encoders, trunk IMU and issued commands.
#include <mujoco/mujoco.h>
#include <string.h>

#define FOR(i, n) for (int i = 0; i < (n); i++)
#define REVERSE(i, n) for (int i = (n); i--;)
#define DT .005
#define SQ(x) ((x) * (x))
#define PRIOR (mjSTATE_QPOS | mjSTATE_QVEL | mjSTATE_WARMSTART)

// One contiguous 72-double row from the Python wrapper.
typedef double Vec3[3];
typedef const double *Input;
typedef struct {
	Vec3 gyro, accel;
	double quat[4], position[31], rate[31];
} Sample;

// 37 pose errors include three rotation axes. Predict 37 rates and three IMU velocities.
enum {
	NV = 37, // velocity block, following 37 pose coordinates
	NOUT = 40,
	COM = 74,	  // trunk center-of-mass displacement in body coordinates
	LOG_MU = 77, // log of the foot coefficient relative to 0.6
	BIAS = 78,
	MODES = 6,
	IMU = BIAS + MODES, // three auxiliary site velocities
	SIZE = 88
};

typedef float Row[SIZE];
#define VAR_V(i) P[NV + i][NV + i]
typedef struct {
	Row P[SIZE];
	double loss[11];		// relative cumulative costs for delays 0 through 10 ticks
	double com[3], bias[MODES + 1]; // bias[0] is always zero
	double half_yaw, drift, prev_q[4], log_mu;
	int lag, queue[8], applied, jitter;
	double shift;
} Filter;

// Float covariance and corrections, double dynamics.
static inline void add_row(int width, float *restrict dest, float *src, float scale) {
	FOR (i, width)
		dest[i] += scale * src[i];
}

// Apply the diagonal during the forward solve only.
typedef float Lane __attribute__((vector_size(32), aligned(4), may_alias));
_Static_assert(SIZE % 8 == 0 && NOUT % 8 == 0, "covariance width");
__attribute__((always_inline)) static inline void solve(
		double factor[NV][NV], int width, float rhs[restrict][width]) {
	REVERSE (i, NV)
		for (int j = NV - 1; j > i; j--)
			if (factor[j][i]) add_row(width, rhs[i], rhs[j], factor[j][i]);
	FOR (i, NV) {
		FOR (k, width) rhs[i][k] *= (float)factor[i][i];
		FOR (j, i)
			if (factor[i][j]) add_row(width, rhs[i], rhs[j], factor[i][j]);
	}
}

// Round spring and damping contributions separately, as in the dense dot product.
__attribute__((optimize("fp-contract=off")))
static void drive_row(float *restrict out, float *row, Row *cross, int k) {
	FOR (j, NOUT)
		out[j] = row[k] * cross[j][k] + row[NV + k] * cross[j][NV + k];
}

// Average after prediction, copy the upper triangle after observations.
static void mirror(Row *P, int average) {
	FOR (i, SIZE) FOR (j, i) {
		float value = P[j][i];
		if (average) P[j][i] = value = .5f * (value + P[i][j]);
		P[i][j] = value;
	}
}

// Hip and ankle errors share two modes per side. Each knee has its own.
static const int mode[31] = {[19] = 1, 2, 0, 3, 1, 2, 4, 5, 0, 6, 4, 5};

// Reuse the planner predictor. Recover contact forces only for the selected command.
int predict(mjModel *, mjData *, const double (*)[31], int);
// Coupled IMU and rotation observations.
static void up(Row *P, float *delta, float *row, float err, float var) {
	Row proj = {0};
	FOR (j, SIZE)
		if (row[j]) {
			add_row(SIZE, proj, P[j], row[j]);
			err -= delta[j] * row[j];
		}
	FOR (j, SIZE)
		var += proj[j] * row[j];
	float inv_var = 1 / fmaxf(1e-10f, var);
	add_row(SIZE, delta, proj, err * inv_var);
	FOR (j, SIZE)
		add_row(SIZE, P[j], proj, -proj[j] * inv_var);
}

// Batch four direct readings. Correct each column for earlier innovations.
__attribute__((optimize("no-associative-math"))) static void observe(Row *restrict P, float *delta, int index, float z, float var,
					Row *restrict proj, int rank) {
	Row *gain = proj + 4;
	float *u = proj[rank];
	memcpy(u, P[index], sizeof(Row));
	FOR (j, index) u[j] = P[j][index];
	FOR (k, rank) {
		FOR (j, index)
			u[j] -= proj[k][index] * gain[k][j];
		for (int j = index; j < SIZE; j++)
			u[j] -= gain[k][index] * proj[k][j];
	}
	float inv_var = 1 / fmaxf(1e-10f, var + u[index]);
	float step = (z - delta[index]) * inv_var;
	add_row(SIZE, delta, u, step);
	FOR (j, SIZE)
		gain[rank][j] = inv_var * u[j];
	// Sweep by columns so all rows in a tile use the same four projections.
	if (rank == 3) {
		for (int t = 0; t < SIZE; t += 8) {
			for (int j = 0; j <= t; j += 8) {
				Lane x[8];
				FOR (r, 8) x[r] = *(Lane *)&P[j + r][t];
				FOR (k, 4) {
					Lane y = *(Lane *)&proj[k][t];
					FOR (r, 8) x[r] -= gain[k][j + r] * y;
				}
				FOR (r, 8) *(Lane *)&P[j + r][t] = x[r];
			}
		}
	}
}

// Differentiate trunk wrench directly at the floating base.
static void trunk(mjModel *m, mjData *d, Input v, Row *A) {
	double *R = d->xmat + 9, *omega = d->cvel + 6, scale = -DT * m->body_mass[1];
	Vec3 alpha, accel, r, t, x;
	mju_mulMatVec3(alpha, R, d->qacc + 3);
	mju_sub3(r, d->xipos + 3, d->xpos + 3);
	mju_sub3(accel, d->qacc, m->opt.gravity);
	mju_cross(t, omega, r);
	mju_cross(x, omega, t);
	mju_addTo3(accel, x);
	mju_cross(t, alpha, r);
	mju_addTo3(accel, t);
	// Use pre-step axes with post-step rates for mj_rnePostConstraint.
	mju_mulMatVec3(t, R, d->qvel + 3);
	mju_subFrom3(t, omega);
	mju_cross(x, v, t);
	mju_addTo3(accel, x);
	FOR (axis, 3) {
		Vec3 e, force, torque;
		FOR (i, 3) e[i] = R[3 * i + axis];
		mju_cross(t, omega, e);
		mju_cross(force, omega, t);
		mju_cross(t, alpha, e);
		mju_addTo3(force, t);
		mju_cross(torque, e, accel);
		mju_cross(t, r, force);
		mju_addTo3(torque, t);
		mju_mulMatTVec3(x, R, torque);
		FOR (i, 3) {
			A[i][COM + axis] = scale * force[i];
			A[i + 3][COM + axis] = scale * x[i];
		}
	}
}

// Each 5 ms row precedes end_tick. Targets use encoder coordinates.
double cpu(void);
// Nested functions capture the model and prior.
_Static_assert(sizeof(Sample) == 72 * sizeof(double), "sensor layout");
_Static_assert(sizeof(Filter) <= 64000, "filter storage");
int f(mjModel *m, mjData *d, Filter *est, Sample *s,
	  double targets[][31], int end_tick, int count, int issued, const double drives[3][31], double deadline) {
	double *v = d->qvel, *q = d->qpos, *quat = q + 3,
		   *prev_q = est->prev_q, *loss = est->loss;
	Row *P = est->P;
	int *queue = est->queue;

	// Infer irregular command arrivals from packet length.
	queue[issued % 8] = end_tick;
	if (issued && count > 4) {
		queue[(issued - 1) % 8] = end_tick - 3;
		est->jitter = 1;
	}

	void align_yaw(double *out, double angle) {
		mju_mulQuat(out, (double[4]){cos(angle), 0, 0, sin(angle)}, s->quat);
	}

	// Fixed Newton settings for constraints outside the direct solve.
	m->opt.iterations = 5;
	m->opt.ls_iterations = 8;

	// Refine initial half yaw with the horizontal gyro direction.
	if (!issued) {
		m->opt.jacobian = mjJAC_DENSE;
		m->opt.disableflags |= mjDSBL_ISLAND | mjDSBL_MIDPHASE;
		double diff[4], spin[3], imu[4];
		mju_rotVecQuat(spin, v + 3, quat);
		mju_negQuat(imu, s->quat);
		mju_mulQuat(diff, quat, imu);
		est->half_yaw = atan2(diff[3], *diff);
		align_yaw(quat, est->half_yaw);
		mju_rotVecQuat(imu, s->gyro, quat);
		est->half_yaw +=
			.5 * atan2(spin[1] * imu[0] - spin[0] * imu[1],
					   7.7 + spin[0] * imu[0] + spin[1] * imu[1]);
		align_yaw(quat, est->half_yaw);
		mju_copy4(prev_q, s->quat);
		FOR (i, 3)
			v[3 + i] += .9 * (s->gyro[i] - v[3 + i]);
		FOR (i, 31) {
			q[7 + i] += .99 * (s->position[i] - q[7 + i]);
			v[6 + i] += .02 * (s->rate[i] - v[6 + i]);
		}
		FOR (i, NV) {
			P[i][i] = SQ(i / 3 == 1 ? .028 : .006);
			VAR_V(i) = SQ(i < 2 ? .17 : i == 2 ? .075 : i < 6 ? .11 : .04);
		}
		FOR (j, 3)
			P[COM + j][COM + j] = SQ(j ? .027 : .014);
		FOR (j, MODES)
			P[BIAS + j][BIAS + j] = SQ(j % 3 == 2 ? .003 : .00212);
		return cpu() >= deadline ? -2 : 4;
	}

	// Refine only from a contiguous first packet.
	if (issued == 1 && end_tick == 4 && count == 4) {
		// Subtract integrated rates to estimate the starting angle.
		FOR (j, 31) {
			double travel = 0, sum = 0;
			FOR (k, count) {
				travel += DT * s[k].rate[j];
				sum += s[k].position[j] - travel - q[7 + j];
			}
			q[7 + j] += sum / (count + 1);
		}
	}

	// Consume even late rows. Save 38 positions, 37 rates and 37 warm starts.
	int stopped = 0;
	for (int tick = end_tick - count; tick < end_tick; tick++, s++) {
		double saved[112];
		mj_getState(m, d, saved, PRIOR);
		Row A[NOUT] = {0}, delta = {0};
		// Integrate specific force at the trunk origin in the previous IMU frame.
		Vec3 imu_v, pred, rot_err, local, rotated;
		mju_scl3(local, s->accel, DT);
		mju_rotVecQuat(rotated, local, quat);
		mju_add3(imu_v, v, rotated);
		imu_v[2] -= DT * 9.81;
		FOR (i, 3) {
			Vec3 axis = {0}, cross;
			A[NV + i][NV + i] = axis[i] = 1;
			mju_cross(cross, axis, local);
			mju_rotVecQuat(rotated, cross, quat);
			FOR (k, 3)
				A[NV + k][i + 3] = rotated[k];
		}
		// Start friction diffusion at 100 ms.
		if (tick == 20)
			P[LOG_MU][LOG_MU] = .0961;
		if (tick >= 20)
			P[LOG_MU][LOG_MU] += 2e-6;

		// After timeout integrate remaining rows with the last calibration and delay.
		if (stopped || cpu() >= deadline) {
inertial_only:
			stopped = 1;
			// A late trial may already have advanced the prior.
			mj_setState(m, d, saved, PRIOR);
			mju_copy3(v,imu_v);
			mju_copy3(v+3,s->gyro);
			mju_copy(v+6,s->rate,31);
			mj_integratePos(m,q,v,DT);
			FOR (i,31) q[7+i] = s->position[i] - est->bias[mode[i]];
			mju_quatIntegrate(prev_q,s->gyro,DT);
			continue;
		}
		int cand = issued - 1, trial = -1, winner = 0, first = 0;
		double best = 1e30, loss_now = 0, win_cost = 0;

		// Compare targets from identical state and contacts.
		int direct = 0, kept = -1;
		double prior[112], torque[31];
		double run(int target) {
			// Preserve the best direct solve before testing a rival.
			if (trial == winner && direct == 1) {
				kept = winner;
				mj_getState(m, d, prior, PRIOR);
				mju_copy(torque, d->actuator_force, 31);
			}
			mj_setState(m, d, saved, PRIOR);
			mju_copy(d->ctrl, targets[target], 31);
			direct = predict(m, d, drives, trial < 0);
			trial = target;
			mju_sub3(pred, v, imu_v);
			double score = 0;
			FOR (j, 31)
				score += 2 * log1p(2 * SQ(v[6 + j] - s->rate[j]));
			return score + 3 * log1p(8e4 * mju_dot3(pred, pred));
		}

		double next[11];
		int lag = est->lag;
		// Score each command once. Drop delays 45 loss units behind.
		FOR (delay, 11) {
			next[delay] = 1e30;
			if (!(loss[delay] < 45)) continue;
			while (cand && queue[cand % 8] + delay > tick) cand--;
			if (cand != trial) {
				if (cpu() >= deadline) goto inertial_only;
				loss_now = run(cand);
			}
			if ((next[delay] = loss[delay] + loss_now) < best) {
				best = next[delay];
				winner = cand;
				win_cost = loss_now;
				first = lag = delay;
			} else if (next[delay] == best && delay < 9)
				lag = (delay + first) / 2;
		}

		// For variable arrival times, check neighboring commands near a switch.
		int last = est->applied, jitter = est->jitter, vote = 0;
		if (jitter && winner < last) winner = last;
		else if (tick >= 16) {
			int sign = winner > last ? 1 : -1, neighbor = winner - sign;
			int age = tick - queue[(winner + (sign < 0)) % 8];
			if (neighbor < issued && age >= 0 && (unsigned)(lag - age) < 2) {
				double dot = 0, norm2 = 0;
				FOR (j, 31) {
					double change = targets[neighbor][j] - targets[winner][j];
					dot += change * (s->rate[j] - v[j + 6]);
					norm2 += change * change;
				}

				// Trust alignment only for the most recent solve.
				if (win_cost <= (jitter ? 11 : 26)) {
					// Vote on delay without changing this prediction.
					if (trial == winner && dot > .7 * sqrt(norm2)) vote = sign;
				} else if (trial != winner || dot > .15 * sqrt(norm2)) {
					if (cpu() >= deadline) goto inertial_only;
					double cost = run(neighbor);
					if (cost + (jitter ? 1 : fmax(16, cost)) < win_cost) {
						vote = sign;
						winner = neighbor;
						jitter = 1;
					}
				}
			}
		}

		// Restore the winner before using its contacts.
		if (trial != winner) {
			if (cpu() >= deadline) goto inertial_only;
			if (winner == kept) {
				mj_setState(m, d, prior, PRIOR);
				mju_copy(d->ctrl, targets[winner], 31);
				mju_copy(d->qacc, d->qacc_warmstart, NV);
				mju_copy(d->actuator_force, torque, 31);
				mju_copy(d->qfrc_actuator + 6, torque, 31);
				direct = 1;
			} else run(winner);
		}
		if (cpu() >= deadline) goto inertial_only;
		if (direct < 0) return -1;
		if (direct) {
			// The direct solver bounds the number of constraint rows.
			double err[d->nefc];
			mj_mulJacVec(m, d, err, d->qacc);
			mju_subFrom(err, d->efc_aref, d->nefc);
			mj_constraintUpdate(m, d, err, NULL, 0);
		}
		// Commit only after solving all trials.
		FOR (i, 11) loss[i] = next[i] - best;
		// Accumulate signed arrival errors. Let isolated misses decay.
		if (lag != est->lag) est->shift = 0;
		if (tick % 4 == 0) est->shift *= .9;
		est->shift += vote;
		if (fabs(est->shift) > 7) {
			lag = mju_clip(lag + (est->shift > 0 ? 1 : -1), 0, 10);
			FOR (i, 11) loss[i] = i == lag ? 0 : 1e30;
			est->shift = 0;
		}
		est->lag = lag;
		est->jitter = jitter;
		est->applied = winner;
		// Inflate velocity uncertainty on impact or unexpected acceleration.
		double gap = .3;
		for (int j=1; j<m->ngeom; j++) if (m->geom_contype[j]) {
			double *size = m->geom_size + 3 * j;
			gap = fmin(gap, d->geom_xpos[3 * j + 2] - *size -
								fabs(d->geom_xmat[j * 9 + 8]) * size[1]);
		}
		double vz_err = imu_v[2] - v[2];
		double shock =
			SQ(v[0] - imu_v[0]) + SQ(v[1] - imu_v[1]) > .06 ? .13 : 0;
		double mismatch = mju_dist3(v, imu_v);

		// Implicit damping applies only to unsaturated motors.
		double mass[NV][NV];
		mj_fullM(m, d, *mass);
		FOR (j, 31) {
			int dof = j + 6;
			double damping = -DT * m->actuator_biasprm[10 * j + 2],
				   force = d->actuator_force[j],
				   *range = m->actuator_forcerange + 2 * j;

			if (force <= *range + .001 || force >= range[1] - .001)
				continue;
			mass[dof][dof] += damping;
			A[dof][dof] = -DT * m->actuator_gainprm[j * 10];
			A[dof][NV + dof] = -damping;
			if (mode[j])
				A[dof][LOG_MU + mode[j]] = A[dof][dof];
		}

		trunk(m, d, saved + 38, A);

		// Three impulse directions per near support.
		double noise[6][NV];
		int dirs = 0;
		if (mismatch > .004 && !shock) {
			double factor[NV][NV];
			FOR (j, 2) {
				// Blend endpoints near the lowest part of the capsule sole.
				int foot = m->jnt_bodyid[25 + j * 6];
				double point[3] = {0}, jac[3][NV], total = 0;
				FOR (i, m->body_geomnum[foot]) {
					int g = m->body_geomadr[foot] + i;
					if (!m->geom_priority[g]) continue;
					double *size = m->geom_size + 3 * g;
					FOR (end, 2) {
						Vec3 p;
						FOR (k, 3)
							p[k] = d->geom_xpos[3 * g + k] +
								   (end ? size[1] : -size[1]) * d->geom_xmat[9 * g + 3 * k + 2];
						p[2] -= size[0];
						double w = fmax(0, .0045 - p[2]);
						mju_addToScl3(point, p, w);
						total += w;
					}
				}
				if (!total) continue;
				if (!dirs) {
					memcpy(factor, mass, sizeof mass);
					mju_cholFactor(*factor, NV, 1e-8);
				}
				mju_scl3(point, point, 1 / total);
				mj_jac(m, d, *jac, 0, point, foot);
				FOR (i, 3) {
					mju_cholSolve(noise[dirs], *factor, jac[i], NV);
					FOR (k, NV)
						noise[dirs][k] *= (i == 2 ? 10 : 5) * mismatch;
					dirs++;
				}
			}
		}

		// Edge sums set normal stiffness, differences set friction sensitivity.
		FOR (row, d->nefc) {
			if (d->efc_state[row] != mjCNSTRSTATE_QUADRATIC) continue;
			double *jac = d->efc_J + NV * row;
			double *kbip = d->efc_KBIP + row * 4, *peer = jac;
			if (d->efc_type[row] == mjCNSTR_CONTACT_PYRAMIDAL) {
				mjContact *contact = d->contact + d->efc_id[row];
				int first = contact->efc_address,
					opposite = first + ((row - first) ^ 1);
				peer = d->efc_J + NV * opposite;
				int *g = contact->geom;
				if (m->geom_priority[g[0]] || m->geom_priority[g[1]]) {
					double force = d->efc_force[row], mu2 = SQ(*contact->friction);
					double slip = kbip[1] * (d->efc_vel[row] - d->efc_vel[opposite]);
					FOR (i, NV) slip += (jac[i] - peer[i]) * d->qacc[i];
					double slope = -2 * (1 + mu2 / (1 + mu2)) * force - .5 * d->efc_D[row] * slip;
					FOR (i, NV)
						A[i][LOG_MU] += DT * (.5 * (jac[i] - peer[i]) * force + jac[i] * slope);
				}
			}
			FOR (i, NV) {
				if (!jac[i]) continue;
				double weight = d->efc_D[row] * jac[i];
				FOR (j, NV) {
					mass[i][j] += weight * jac[j];
					A[i][j] -=
						DT * weight * kbip[0] * kbip[2] * (jac[j] + peer[j]) * .5;
					A[i][NV + j] -= DT * weight * kbip[1] * jac[j];
				}
			}
		}

		// Convert encoder derivatives to bias coordinates. Mode IDs start at one.
		FOR (j,31) if (mode[j]) FOR (i,NV)
			A[i][LOG_MU + mode[j]] -= A[i][6 + j];

		// Store inverse pivots and negative lower multipliers for both products.
		REVERSE (i, NV) {
			mass[i][i] = 1 / mass[i][i];
			REVERSE (j, i) {
				if (!mass[i][j]) continue;
				double scale = -mass[i][j] * mass[i][i];
				FOR (k, j + 1)
					mass[j][k] += scale * mass[i][k];
				mass[i][j] = scale;
			}
		}

		// Propagate changed rows including IMU velocities.
		Row cross[NOUT]={0};
		float cov[NOUT][NOUT];
		// Recheck sparsity each tick as contacts and observations change.
		unsigned char column[NOUT][IMU];
		int used[NOUT] = {0};
		FOR (i,NOUT) FOR (k,IMU) if (A[i][k]) {
			column[i][used[i]++]=k;
			add_row(SIZE,cross[i],P[k],A[i][k]);
		}
		solve(mass, SIZE, cross);
		FOR (i, NV)
			add_row(SIZE, cross[i], P[NV + i], 1);
		FOR (i, NOUT) {
			if (!used[i]) {
				memset(cov[i], 0, sizeof cov[i]);
			} else if (used[i] == 2 && column[i][1] == column[i][0] + NV) {
				drive_row(cov[i], A[i], cross, column[i][0]);
			} else {
				FOR (j, NOUT) {
					float sum = 0;
					FOR (k, SIZE)
						sum += A[i][k] * cross[j][k];
					cov[i][j] = sum;
				}
			}
		}
		solve(mass, NOUT, cov);
		FOR (i, NV)
			FOR (j, NOUT)
				cov[i][j] += cross[j][NV + i];
		FOR (i, NOUT) {
			int index = i < NV ? NV + i : IMU + i - NV;
			FOR (j,NV) P[index][j] = P[j][index] = cross[i][j];
			for (int j=COM; j<IMU; j++) P[index][j] = P[j][index] = cross[i][j];
			FOR (j,NV) P[index][NV+j] = cov[i][j];
			FOR (j,3) P[index][IMU+j] = cov[i][NV+j];
		}

		// Add acceleration, impact and support impulse noise.
		FOR (i, NV) {
			double sigma = i < 3 ? .0014 : i < 6 ? .013 : i >= 25 ? .028 : .012;
			VAR_V(i) += SQ(sigma + .08 * fabs(v[i] - saved[38+i]));
			if (i < 2) VAR_V(i) += shock;
			FOR (k, dirs)
				FOR (j, NV)
					P[NV + i][NV + j] += noise[k][i] * noise[k][j];
		}

		// Integrate pose covariance on both sides, then symmetrize.
		FOR (i, NV)
			add_row(SIZE, P[i], P[NV + i], DT);
		FOR (i, SIZE)
			FOR (j, NV)
				P[i][j] += DT * P[i][NV + j];
		mirror(P, 1);

		// Inflate uncertainty with prediction error.
		double rate_error = 0;
		FOR (i, 31)
			rate_error += SQ(v[i + 6] - s->rate[i]);
		FOR (i, NV) {
			VAR_V(i) += SQ((i < 3 ? .42 : i < 6 ? 2.4 : 4) * mismatch);
			if (rate_error > 5.2 || shock)
				VAR_V(i) += i < 3 ? .0001 : i < 6 ? .004 : .08;
		}

		// Match inertial and root velocities using the correlated IMU columns.
		FOR (i, 3) {
			Row jac = {0};
			jac[NV+i] = 1;
			jac[IMU+i] = -1;
			up(P, delta, jac, imu_v[i] - v[i], 1.1e-6);
		}

		// Correct heading from the vertical component of gyro drift.
		mju_quatIntegrate(prev_q, s->gyro, DT);
		mju_subQuat(rot_err, s->quat, prev_q);
		mju_rotVecQuat(pred, rot_err, prev_q);
		est->drift += .045 * (pred[2] * tick / (tick + 195.) - est->drift);
		pred[2] = 0;
		double aligned[4] = {1};
		mju_quatIntegrate(aligned, pred, .021);
		mju_mulQuat(prev_q, aligned, prev_q);
		align_yaw(aligned, est->half_yaw - .5 * est->drift);

		// Fuse the strongest rotation component before weaker direct readings.
		mju_subQuat(rot_err, aligned, quat);
		double R[9];
		mju_quat2Mat(R, quat);
		double norm = hypot(R[7], R[8]) + 1e-7, sine = R[7]/norm, cosine = R[8]/norm;
		up(P, delta, (Row){[4] = sine, cosine},
		   rot_err[1] * sine + rot_err[2] * cosine, 7.06e-6);
		// Reuse transition storage for observations.
		FOR (i, 34) {
			int j = i - 3, rank = 2 * (i % 2);
			double angle = i < 3 ? rot_err[i] : s->position[j] - q[i + 4] - est->bias[mode[j]];
			double speed = (i < 3 ? s->gyro[i] : s->rate[j]) - v[i + 3];
			observe(P, delta, i + 3, angle, i < 3 ? .00084 : .0000333, A, rank);
			observe(P, delta, NV + i + 3, speed, i < 3 ? .01333 : .08333, A, rank + 1);
		}
		mirror(P, 0);

		// Remove encoder bias from angles and offset future drive targets.
		double dx[NV];
		FOR (i, NV) {
			dx[i] = delta[i];
			v[i] += delta[NV + i];
		}
		FOR (i, MODES)
			est->bias[i + 1] += delta[BIAS + i];
		FOR (j, 31) {
			if (!mode[j]) continue;
			dx[j + 6] -= delta[LOG_MU + mode[j]];
			m->actuator_biasprm[10 * j] =
				-est->bias[mode[j]] * m->actuator_gainprm[10 * j];
		}
		mj_integratePos(m, q, dx, 1);

		// Upward acceleration in a predicted gap suggests missed contact. Lower the base.
		if (gap > 0 && vz_err > .016 + gap) {
			double drop = fmin(gap, .06);
			q[2] -= .7 * drop;
			v[2] -= .015 * drop / DT;
		}

		// Bound both friction steps and accumulated change.
		est->log_mu =
			mju_clip(est->log_mu + mju_clip(delta[LOG_MU], -.07, .07), -.7, .7);
		FOR (i, m->ngeom) if (m->geom_priority[i])
			m->geom_friction[3 * i] = .6 * exp(est->log_mu);
		FOR (i, 3) {
			double offset = mju_clip(est->com[i] + delta[COM + i], -.12, .12);
			m->body_ipos[3 + i] += offset - est->com[i];
			est->com[i] = offset;
		}

	}

	// The inferred delay includes computation.
	return stopped || cpu() >= deadline ? -2 : est->lag;
}

// Inspect IEEE exponents through integer bits even under fast-math.
static int finite_input(Input x, size_t n) {
	unsigned bad = 0;
	for (size_t i = 0; i < n; i++) {
		uint64_t bits;
		memcpy(&bits, x + i, 8);
		bad |= (bits >> 52 & 2047) == 2047;
	}
	return !bad;
}

// Validate the estimated pose and transfer only after all checks pass.
__attribute__((optimize("no-fast-math")))
int relay(const mjModel *m, const mjData *d, mjModel *a, mjData *b) {
	FOR (i,mjNWARNING) if (d->warning[i].number) return 0;
	FOR (i,38) if (!(fabs(d->qpos[i]) <= (i<7 ? 1e5 : 10))) return 0;
	FOR (i,37) if (!(fabs(d->qvel[i]) <= 1000)) return 0;
	mju_copy(a->body_ipos,m->body_ipos,3*m->nbody);
	mju_copy(a->geom_friction,m->geom_friction,3*m->ngeom);
	mju_copy(b->qpos,d->qpos,38);
	mju_copy(b->qvel,d->qvel,37);
	mju_zero(b->qacc_warmstart,37);
	return 1;
}

extern int command(void **,double *,Input,Input,Input,Input,Input,double *,int,int,int,double);
// Reject an invalid packet before consuming the filter.
__attribute__((optimize("no-fast-math")))
int drive(void **x, Sample *rows, double *sent, Input q, Input v, Input p, Input r, Input l,
          double *out, int tick, int k, int n, size_t h, double deadline) {
	if (!finite_input((Input)rows,72*(size_t)k) || !finite_input(sent,31*(size_t)n) ||
	    !finite_input(q,38*h) || !finite_input(v,37*h) || !finite_input(p,42*h) ||
	    !finite_input(r,56*h) || !finite_input(l,42*h)) return -4;
	mjData *d=x[1];
	int lag=f(x[0],d,x[5],rows,(double (*)[31])sent,tick,k,n,x[6],deadline);
	Input t=d->qpos+3;
	if ((lag!=-2 && (lag<0 || lag>10)) || !(fabs(mju_dot(t,t,4)-1)<=.002) ||
	    !relay(x[0],d,x[2],x[3])) return -3;
	return command(x,sent,q,v,p,r,l,out,lag,n,h<51?h:51,deadline);
}
