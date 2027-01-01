// X2 encoder and IMU observer.
#include <mujoco/mujoco.h>
#include <time.h>

typedef double f64;
typedef float f32;

static int expired(f64 stop_at) {
	struct timespec t;
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
	return t.tv_sec + 1e-9*t.tv_nsec > stop_at;
}

// Implicit Coulomb friction.
static f64 drag(const mjModel *m, int i, f64 v, f64 dt) {
	f64 f=m->dof_frictionloss[i], u=dt*f/fmax(1e-8,m->dof_armature[i]);
	return f/sqrt(v*v+1./12+u*u);
}

#define FOR(i, n) for (int i = 0; i < (n); i++)
#define FOR_DOF(i) FOR (i, NV)
// Estimate every drive offset in a press.
#ifndef PALMS
#define PALMS 0
#endif
#define REVERSE(i, n) for (int i = (n); i--;)
#define DT .005
#define SQ(x) ((x) * (x))
#define SNAPSHOT (mjSTATE_QPOS | mjSTATE_QVEL | mjSTATE_WARMSTART)

typedef f64 Vec3[3];
typedef struct {
	Vec3 gyro, accel;
	f64 quat[4], position[31], rate[31];
} Sample;

// Small-angle covariance.
enum {
	NV=37, // rates follow 37 pose coordinates
	NY=40, // rates and IMU velocity
	COM=74,      // torso COM shift in body frame
	FRICTION=77, // log(foot friction / 0.6)
	BIAS=78,
	MODES=PALMS ? 29 : 6,
	IMU=BIAS + MODES, // three auxiliary site velocities
	SIZE=PALMS ? 112 : 88
};

typedef f32 Row[SIZE];
#define VAR(i) P[(i)][(i)]
typedef struct {
	Row P[SIZE];
	f64 loss[11];        // relative delay costs, 0 to 10 ticks
	f64 com[3], bias[MODES+1]; // bias[0] is always zero
	f64 half_yaw, drift, last_quat[4], log_friction;
	int lag, issued_at[8], applied, jitter;
#if !PALMS
	f64 first_rate[29];
	int age;
#endif
} Filter;

static inline void add_row(int width, f32 *restrict dest, f32 *src, f32 scale) {
	FOR(i,width) dest[i]+=scale*src[i];
}

// Leave the three IMU rows unchanged.
static void solve(f64 L[NV][NV], int n, f32 rhs[restrict][n]) {
	REVERSE(i,NV) {
		FOR(j,i) if (L[i][j]) add_row(n, rhs[j], rhs[i], L[i][j]);
		FOR(k,n) rhs[i][k]*=(f32)L[i][i];
	}
	FOR_DOF(i)
		FOR(j,i) if (L[i][j]) add_row(n, rhs[i], rhs[j], L[i][j]);
}

// Shared hip and ankle biases per leg.
static int mode(int j) {
	static const int leg[31]={1,2,0,3,1,2,4,5,0,6,4,5};
	return PALMS ? (j < 29 ? j+1 : 0) : leg[j];
}

// Coupled IMU updates.
static void up(Row *P, f32 *delta, f32 *row, f32 err, f32 var) {
	Row u={0};
	FOR(j,SIZE)
		if (row[j]) {
			add_row(SIZE, u, P[j], row[j]);
			err-=delta[j]*row[j];
		}
	FOR(j,SIZE) var+=u[j]*row[j];
	f32 prec=1/fmaxf(1e-10f, var);
	add_row(SIZE, delta, u, err*prec);
	FOR(j,SIZE) add_row(SIZE, P[j], u, -u[j]*prec);
}

// Four sequential observations in each batch.
__attribute__((optimize("no-associative-math")))
static void observe(Row *restrict P, f32 *delta, int i, f32 z, f32 var,
					Row *restrict proj, int rank) {
	Row *gain=proj+4;
	f32 *u=proj[rank];
	// Read the upper triangle.
	FOR(j,i) u[j]=P[j][i];
	for (int j=i; j < SIZE; j++)
		u[j]=P[i][j];
	FOR(k,rank) {
		FOR(j,i) u[j]-=proj[k][i]*gain[k][j];
		for (int j=i; j < SIZE; j++)
			u[j]-=gain[k][i]*proj[k][j];
	}
	f32 prec=1/fmaxf(1e-10f, var + u[i]);
	// Blend with truncated moments.
	f32 err=z - delta[i], step=err*prec;
	if (PALMS) {
		f64 width=i < 6 ? .05 : i < NV ? .01 : i < NV+6 ? .2 : .5;
		f64 spread=u[i] + .002*width*width + (i < 6 ? .00002 : 0);
		f64 inv=1/sqrt(spread), lo=(err - width)*inv, hi=(err + width)*inv;
		f64 area=erf(.70710678*hi) - erf(.70710678*lo);
		if (area > 2e-7) {
			f64 left=.79788456*exp(-.5*lo*lo)/area;
			f64 right=.79788456*exp(-.5*hi*hi)/area;
			f64 mean=left - right;
			step+=.8*(mean*inv - step);
			prec+=.8*(fmax(0, (mean*mean + hi*right - lo*left)/spread) - prec);
		}
	}
	add_row(SIZE, delta, u, step);
	FOR(j,SIZE) gain[rank][j]=prec*u[j];
	if (rank == 3) {
		typedef f32 Lane __attribute__((vector_size(32), aligned(1), may_alias));
		// One projection read per tile, preserving gain order.
		for (int t=0; t < SIZE; t+=8)
			for (int j=0; j < t+8; j+=8) {
				Lane z[8];
				FOR(r,8) z[r]=*(Lane *)(P[j+r]+t);
				FOR(k,4) {
					Lane u=*(Lane *)(proj[k]+t);
					FOR(r,8) z[r]-=gain[k][j+r]*u;
				}
				FOR(r,8) *(Lane *)(P[j+r]+t)=z[r];
			}
	}
}

// 5 ms sensor rows, exclusive end and encoder targets.
_Static_assert(sizeof(Sample) == 72 * sizeof(f64), "sensor layout");
_Static_assert(sizeof(Filter) <= 64000, "filter storage");
int f(mjModel *m, mjData *d, Filter *obs, Sample *s,
	  f64 targets[][31], int end_tick, int count, int issued, f64 stop_at) {
	f64 *v=d->qvel, *q=d->qpos, *base=q+3,
	    *arm=m->site_pos, *last_quat=obs->last_quat, *loss=obs->loss;
	Row *P=obs->P;
	int hold=PALMS && issued > 78;
	int *issued_at=obs->issued_at;

	// Reset torque before speed taper.
	void lim(f64 *vel) {
		FOR(i,31) {
			f64 *range=m->actuator_forcerange+2*i, effort=fmax(-*range, range[1]),
			    speed=vel[i+6];
			*range=-effort;
			range[1]=effort;
			// Infer speed from torque and joint group.
			range[speed > 0]*=fmax(0, fmin(1, 10*(1 - fabs(speed) /
				(effort > 99 ? 11.936 : effort == 24 ? 15.077
				 : effort > 5 ? (i < 12 ? 13.087 : 13.088)
				 : i < 29 ? 4.188 : i < 30 ? 6.019 : 6.28))));
		}
	}

	// Track eight arrivals. Approximate skipped steps.
	issued_at[issued%8]=end_tick;
	if (issued && count > 4) {
		issued_at[(issued-1)%8]=end_tick-3;
		obs->jitter=1;
	}

	void align_yaw(f64 *out, f64 angle) {
		mju_mulQuat(out, (f64[4]){cos(angle), 0, 0, sin(angle)}, s->quat);
	}

	// Anchor heading, reducing gyro correction at rest.
	if (!issued) {
#if !PALMS
		m->opt.jacobian=mjJAC_SPARSE;
		m->opt.disableflags |= mjDSBL_FRICTIONLOSS;
		m->opt.iterations=5;
		m->opt.ls_iterations=8;
#endif
		m->opt.disableflags |= mjDSBL_ISLAND;
		f64 dq[4], spin[3], imu[4];
		mju_rotVecQuat(spin, v+3, base);
		mju_negQuat(imu, s->quat);
		mju_mulQuat(dq, base, imu);
		obs->half_yaw=atan2(dq[3], *dq);
		align_yaw(base, obs->half_yaw);
		mju_rotVecQuat(imu, s->gyro, base);
		obs->half_yaw +=
			.5*atan2(spin[1]*imu[0] - spin[0]*imu[1],
					   7.7 + spin[0]*imu[0] + spin[1]*imu[1]);
		align_yaw(base, obs->half_yaw);
		mju_copy(last_quat, s->quat, 4);
		FOR(i,3) v[3+i]+=.9*(s->gyro[i] - v[3+i]);
		FOR(i,31) {
			q[7+i]+=.99*(s->position[i] - q[7+i]);
			v[6+i]+=.02*(s->rate[i] - v[6+i]);
		}
		FOR_DOF(i) {
			VAR(i)=SQ(i/3 == 1 ? .028 : .006);
			VAR(NV+i)=SQ(i < 2 ? .17 : i == 2 ? .075 : i < 6 ? .11 : .04);
		}
		FOR(j,3) VAR(COM+j)=SQ(j ? .027 : .014);
		FOR(j,MODES)
			VAR(BIAS+j)=SQ(PALMS ? .005 : j%3 == 2 ? .003 : .00212);
#if !PALMS
		mju_copy(obs->first_rate, s->rate, 29);
		FOR(i,11) loss[i]=(11 - i)/66.;
		obs->lag=3;
#endif
		return expired(stop_at) ? -90 : 4;
	}

#if !PALMS
	// Detect age at the first rate or force change.
	if (issued == 1) {
		f64 gravity[3];
		mju_rotVecQuat(gravity,(f64[]){0,0,9.81},
					   (f64[]){last_quat[0],-last_quat[1],-last_quat[2],-last_quat[3]});
		int a=0;
		f64 delta[29];
		while (a < count && (mju_sub(delta, s[a].rate, obs->first_rate, 29), mju_norm(delta, 29) < 3.35) &&
			   mju_dist3(s[a].accel, gravity) < 1.7)
			a++;
		if (a < count && a <= 3) {
			obs->age=a;
			s+=a;
			count-=a;
		}
	}
	end_tick-=obs->age;
#endif
	if (!PALMS && issued == 1 && end_tick == count && count <= 4) {
		// Back out the initial encoder angle.
		FOR(j,31) {
			f64 displacement=0, sum=0;
			FOR(k,count) {
				displacement+=DT*s[k].rate[j];
				sum+=s[k].position[j] - displacement - q[7+j];
			}
			q[7+j]+=sum/(count+1);
		}
	}

	// World IMU velocity including the lever and gravity.
	void imu_velocity(f64 *world, Row *jac, f64 *accel) {
		Vec3 local;
		mju_cross(local, v+3, arm);
		if (accel) mju_addToScl3(local, accel, DT);
		mju_rotVecQuat(world, local, base);
		mju_addTo3(world, v);
		if (accel) world[2]-=DT*9.81;
		if (jac) {
			FOR(i,3) {
				Vec3 axis={0}, cross, derivative;
				axis[i]=jac[i][NV+i]=1;
				FOR(j,2) {
					mju_cross(cross, axis, j ? arm : local);
					mju_rotVecQuat(derivative, cross, base);
					FOR(k,3) jac[k][NV*j+i+3]=derivative[k];
				}
			}
		}
	}

	// Timeout aligns last reading without solving.
	int interrupted(int tick, int advanced) {
		int left=end_tick - tick;
		Sample *last=s + left-1;
		f64 dt=(left - advanced)*DT;
		d->time+=dt;
		mju_addToScl3(q, v, dt);
		mju_quatIntegrate(base, last->gyro, dt);
		mju_quatIntegrate(last_quat, last->gyro, left*DT);
		mju_copy3(v+3, last->gyro);
		FOR(j,31) {
			q[7+j]=last->position[j] - obs->bias[mode(j)];
			v[6+j]=last->rate[j];
		}
		mju_zero(d->qacc_warmstart, NV);
		if (tick <= 20 && end_tick > 20) VAR(FRICTION)=.0961;
		return -90;
	}

	// Save q, v and warm start for each tick.
	for (int tick=end_tick - count; tick < end_tick; tick++, s++) {
		if (expired(stop_at)) return interrupted(tick, 0);
		f64 saved[112];
		mj_getState(m, d, saved, SNAPSHOT);
		Row F[NY]={0}, imu_jac[3]={0}, delta={0};
		Vec3 sensed, pred, drot;
		imu_velocity(sensed, F + NV, s->accel);
#if !PALMS
		// Delay hypotheses share targets. Ten ticks span at most four commands.
		int which[11], oldest=issued-1;
		FOR(i,11) {
			while (oldest && issued_at[oldest%8] + i > tick) oldest--;
			which[i]=oldest;
		}
		if ((unsigned)obs->lag > 10) return -1;
		int center=which[obs->lag];
		if (which[0] - oldest > 3) return -1;
		lim(v);
		mju_copy(d->ctrl, targets[center], 31);
		// Solve support and stops with bounded bearing drag.
		FOR(j,31) {
			int i=j+6;
			m->dof_damping[i]=drag(m,i,d->qvel[i],DT);
		}
		mj_step(m, d);
		if (expired(stop_at)) return interrupted(tick, 1);
#else
		int cmd=issued-1, trial=-1, winner=0, first_tie=0;
		f64 best=1e30, cost=0, win_cost=0;

		// In a press, reuse kinematics and contacts across commands.
		f64 run(int target) {
			mj_setState(m, d, saved, SNAPSHOT);
			mju_copy(d->ctrl, targets[target], 31);
			lim(v);
			if (trial < 0) mj_step(m, d);
			else {
				mj_forwardSkip(m, d, mjSTAGE_VEL, 1);
				mj_implicit(m, d);
			}
			trial=target;
			imu_velocity(pred, 0, 0);
			mju_subFrom3(pred, sensed);
			f64 score=0;
			FOR(joint,31) score+=2*log1p(2*SQ(v[6+joint] - s->rate[joint]));
			return score+3*log1p(8e4*mju_dot3(pred, pred));
		}

		// Newest first. Reuse ties and prune costly delays.
		FOR(delay,11) {
			if (loss[delay] < 45) {
				while (cmd && issued_at[cmd%8] + delay > tick)
					cmd--;
				if (cmd != trial)
					cost=run(cmd);
				if ((loss[delay]+=cost) < best) {
					best=loss[delay];
					winner=cmd;
					win_cost=cost;
					first_tie=obs->lag=delay;
				} else if (loss[delay] == best && delay < 9) {
					obs->lag=(delay + first_tie)/2;
				}
			} else {
				loss[delay]=1e30;
			}
		}
		FOR(i,11) loss[i]-=best;

		// Near switches, test a neighbor. Jitter rules out older commands.
		int previous=obs->applied, jitter=obs->jitter;
		if (jitter && winner < previous) winner=previous;
		else if (tick >= 16 && win_cost > (jitter ? 11 : 26)) {
			int advancing=winner > previous, neighbor=winner + (advancing ? -1 : 1),
				age=tick - issued_at[(winner+!advancing)%8];
			if (neighbor < issued && age >= 0 && (unsigned)(obs->lag - age) < 2) {
				f64 alignment=0, norm2=0;
				FOR(joint,31) {
					f64 change=targets[neighbor][joint] - targets[winner][joint];
					alignment+=change*(s->rate[joint] - v[joint+6]);
					norm2+=change*change;
				}

				// Alignment is valid only for the last trial.
				if (trial != winner || alignment > .15*sqrt(norm2)) {
					f64 alternative=run(neighbor);
					if (alternative + (jitter ? 1 : fmax(16, alternative)) < win_cost) {
						winner=neighbor;
						obs->jitter=1;
					}
				}
			}
		}

		// Restore the winner.
		obs->applied=winner;
		if (trial != winner) run(winner);
#endif
		imu_velocity(pred, imu_jac, 0);
#if !PALMS
		Vec3 dv_imu;
		mju_sub3(dv_imu, sensed, pred);
#endif
		// Capsule clearance and horizontal impact detection.
		f64 gap=.3;
		FOR(j,m->ngeom) {
			if (!j || !m->geom_contype[j]) continue;
			f64 *size=m->geom_size+3*j;
			gap=fmin(gap, d->geom_xpos[3*j+2] - *size -
								fabs(d->geom_xmat[j*9+8])*size[1]);
		}
		f64 dz=sensed[2] - pred[2];
		f64 shock =
			SQ(pred[0] - sensed[0]) + SQ(pred[1] - sensed[1]) > .06 ? .13 : 0;
		f64 mismatch=mju_dist3(pred, sensed);

		// Adapt grip after 100 ms.
		if (tick == 20) VAR(FRICTION)=.0961;
		if (tick >= 20) VAR(FRICTION)+=2e-6;

		// Saturation retains damping only.
		{
#if !PALMS
			f32 impulse[NV][4]={0};
#endif
			f64 mass[NV][NV];
			mj_fullM(m, d, *mass);
			FOR(j,31) {
				int dof=j+6;
				f64 damping=-DT*m->actuator_biasprm[10*j+2],
				    force=d->actuator_force[j],
				    *range=m->actuator_forcerange+2*j;
#if !PALMS
				f64 *b=m->actuator_biasprm+10*j;
				for (int c=oldest; c <= which[0]; c++) {
					if (c == center) continue;
					f64 u=b[0] + b[1]*(d->actuator_length[j] - targets[c][j])
							   + b[2]*d->actuator_velocity[j];
					impulse[dof][c%4]=DT*(mju_clip(u, *range, range[1]) - force);
				}
#endif
				f64 b_drag=DT*m->dof_damping[dof];
				F[dof][NV+dof]=-b_drag;
				damping+=b_drag;
				mass[dof][dof]+=damping;
				if (force <= *range + .001 || force >= range[1] - .001)
					continue;
				F[dof][dof]=-DT*m->actuator_gainprm[j*10];
				F[dof][NV+dof]=-damping;
				if (mode(j))
					F[dof][FRICTION+mode(j)]=F[dof][dof];
			}

			// Torso COM sensitivity.
			f64 accel[6], vel[6];
			mj_rnePostConstraint(m, d);
			mj_objectAcceleration(m, d, mjOBJ_BODY, 18, accel, 0);
			mj_objectVelocity(m, d, mjOBJ_BODY, 18, vel, 0);
			FOR(axis,3) {
				Vec3 basis, cross, force, torque;
				f64 tau[NV]={0};
				FOR(i,3) basis[i]=d->xmat[162+3*i+axis];
				mju_cross(cross, vel, basis);
				mju_cross(force, vel, cross);
				mju_cross(cross, accel, basis);
				mju_addTo3(force, cross);
				mju_cross(torque, basis, accel+3);
				mj_applyFT(m, d, force, torque, d->xipos+54, 18, tau);
				FOR_DOF(i) F[i][COM+axis]=-DT*m->body_mass[18]*tau[i];
			}

			// Three impulse axes at each support.
			f64 noise[6][NV];
			int naxis=0;
			if (mismatch > (PALMS ? .001 : .004) && !shock) {
				f64 factor[NV][NV];
				FOR(j,2) {
					int foot=(PALMS ? 25 : 7) + j*7;
					f64 *R=d->xmat+9*foot, point[3], jac[3][NV];
					if (PALMS) {
						// Roll the wrist contact.
						mju_mulMatVec3(point, R, (Vec3){0, 0, R[8] > 0 ? -.151 : -.02});
						point[2]-=.035;
					} else mju_mulMatVec3(point, R,
								   (Vec3){.038 - .087*mju_clip(45*R[6], -1, 1),
											   -.034*mju_clip(45*R[7], -1, 1), -.073});
					mju_addTo3(point, d->xpos+3*foot);
					if (point[2] > .0045)
						continue;
					// Factor only with support.
					if (!naxis) {
						mju_copy(*factor, *mass, NV*NV);
						mju_cholFactor(*factor, NV, 1e-8);
					}
					mj_jac(m, d, *jac, 0, point, foot);
					FOR(i,3) {
						mju_cholSolve(noise[naxis], *factor, jac[i], NV);
						FOR_DOF(k)
							noise[naxis][k]*=(PALMS ? .7 : 1)*(i == 2 ? 10 : 5)*mismatch;
						naxis++;
					}
				}
			}

			// Opposite edges isolate normal stiffness and friction.
#if !PALMS
			int rows=d->nefc;
			f64 contacts[rows*NV+1];
			mju_sparse2dense(contacts, d->efc_J, rows, NV, d->efc_J_rownnz,
							 d->efc_J_rowadr, d->efc_J_colind);
#define JAC contacts
#else
#define JAC d->efc_J
#endif
			FOR(c,d->nefc) {
				if (d->efc_state[c] == mjCNSTRSTATE_QUADRATIC) {
					f64 *jac=JAC + c*NV,
					    *kbip=d->efc_KBIP + c*4, *peer=jac;
					if (d->efc_type[c] == mjCNSTR_CONTACT_PYRAMIDAL) {
						mjContact *contact=d->contact + d->efc_id[c];
						int first=contact->efc_address,
							opposite=first + ((c - first) ^ 1);
						peer=JAC + opposite*NV;
						int *priority=m->geom_priority;
						if (priority[contact->geom[0]] || priority[contact->geom[1]]) {
							f64 force=d->efc_force[c],
							    relative=kbip[1]*(d->efc_vel[c] - d->efc_vel[opposite]);
							FOR_DOF(i) relative+=(jac[i] - peer[i])*d->qacc[i];
							f64 mu2=SQ(*contact->friction);
							f64 derivative=-2*(1 + mu2/(1 + mu2))*force -
								.5*d->efc_D[c]*relative;
							FOR_DOF(i)
								F[i][FRICTION]+=DT*(.5*(jac[i] - peer[i])*force + jac[i]*derivative);
						}
					}
					FOR_DOF(i) {
						if (jac[i]) {
							f64 weight=d->efc_D[c]*jac[i];
							FOR_DOF(j) {
								mass[i][j]+=weight*jac[j];
								F[i][j]-=DT*weight*kbip[0]*kbip[2]*(jac[j] + peer[j])*.5;
								F[i][NV+j]-=DT*weight*kbip[1]*jac[j];
							}
						}
					}
				}
			}
#undef JAC

			// Subtract angle response to bias.
			FOR(j,29)
				if (mode(j))
					FOR_DOF(i) F[i][FRICTION+mode(j)]-=F[i][6+j];

			// Reuse inverse pivots and multipliers.
			REVERSE(i,NV) {
				mass[i][i]=1/mass[i][i];
				REVERSE(j,i) {
					if (mass[i][j]) {
						f64 scale=-mass[i][j]*mass[i][i];
						FOR(k,j+1) mass[j][k]+=scale*mass[i][k];
						mass[i][j]=scale;
					}
				}
			}

#if !PALMS
			solve(mass, 4, impulse);
			// Score distinct commands on joints and IMU velocity.
			int winner=0;
			f64 score[11], cost=0, best=1e30;
			FOR(i,11) {
				if (!i || which[i] != which[i-1]) {
					int col=which[i]%4;
					f64 err2=0;
					FOR(k,3) {
						f64 e=dv_imu[k];
						FOR(j,6) e-=imu_jac[k][NV+j]*impulse[j][col];
						err2+=e*e;
					}
					cost=log1p(3e4*err2);
					for (int j=6; j < NV; j++)
						cost+=log1p(2*SQ(v[j] + impulse[j][col] - s->rate[j-6]));
				}
				score[i]=cost;
				best=fmin(best, cost);
			}
			// Allow delay to vary per command.
			f64 sum=0, mean=0;
			FOR(i,11) {
				score[i]=(loss[i] + 1e-5)*(.005 + exp(1.2*(best - score[i])));
				sum+=score[i];
				if (score[i] > score[winner]) winner=i;
			}
			FOR(i,11) {
				loss[i]+=(score[i]/sum - loss[i])*(6. / (6 + tick));
				mean+=i*loss[i];
			}
			obs->lag=loss[winner] > .7 ? winner : (int)(mju_clip(mean, 0, 10) + .5);

			if (which[winner] != center) {
				f64 dv[NV];
				FOR_DOF(j) dv[j]=impulse[j][which[winner]%4];
				mju_copy(d->ctrl, targets[which[winner]], 31);
				mju_addTo(v, dv, NV);
				mj_integratePos(m, q, dv, DT);
				imu_velocity(pred, imu_jac, 0);
				mju_sub3(dv_imu, sensed, pred);
				dz=dv_imu[2];
				mismatch=mju_norm3(dv_imu);
				shock=mju_dot(dv_imu, dv_imu, 2) > .06 ? .13 : 0;
			}
#endif
			// Form F P and F P F' for rates and the IMU.
			Row FP[NY]={0};
			f32 FPFt[NY][NY];
			FOR(i,NY) FOR(k,IMU)
				if (F[i][k]) add_row(SIZE, FP[i], P[k], F[i][k]);
			solve(mass, SIZE, FP);
			FOR_DOF(i) add_row(SIZE, FP[i], P[NV+i], 1);
			FOR(i,NY) {
				FOR(j,NY) {
					f32 sum=0;
					FOR(k,SIZE) sum+=F[i][k]*FP[j][k];
					FPFt[i][j]=sum;
				}
			}
			solve(mass, NY, FPFt);
			FOR_DOF(i) FOR(j,NY) FPFt[i][j]+=FP[j][NV+i];
			FOR(i,NY) {
				int idx=i < NV ? NV+i : IMU + i - NV;
				FOR(j,IMU)
					if (j < NV || j >= COM) P[idx][j]=P[j][idx]=FP[i][j];
				FOR(j,NY) P[idx][j < NV ? NV+j : IMU+j-NV]=FPFt[i][j];
			}

			// Process noise includes contacts.
			FOR_DOF(i) {
				VAR(NV+i)+=SQ(
					(i < 3 ? .0014 : i < 6 ? .013 : i < 18 ? (hold ? .004 : .028) : .012) +
					(hold && i >= 6 && i < 18 ? .01 : .08)*fabs(v[i] - saved[38+i]));
				if (i < 2) VAR(NV+i)+=shock;
				FOR(k,naxis) FOR_DOF(j)
					P[NV+i][NV+j]+=noise[k][i]*noise[k][j];
			}

			// Integrate rates and restore symmetry.
			FOR_DOF(i) add_row(SIZE, P[i], P[NV+i], DT);
			FOR(i,SIZE) FOR_DOF(j) P[i][j]+=DT*P[i][NV+j];
			FOR(i,SIZE)
				FOR(j,i) P[i][j]=P[j][i]=.5f*(P[i][j] + P[j][i]);
		}

		// Inflate on model mismatch.
		f64 rate_error=0;
		FOR(i,31) rate_error+=SQ(v[i+6] - s->rate[i]);
		FOR_DOF(i) {
			VAR(NV+i)+=SQ((i < 3 ? .42 : i < 6 ? 2.4 : PALMS && i < 18 ? .2 : 4)*mismatch*(PALMS && issued > 75 ? .25 : 1));
			if (rate_error > 5.2 || shock)
				VAR(NV+i)+=i < 3 ? .0001 : i < 6 ? .004 : .08;
		}

		// Retain IMU cross-covariance.
		FOR(i,3) {
			imu_jac[i][IMU+i]=-1;
			up(P, delta, imu_jac[i], sensed[i] - pred[i], 1.1e-6);
		}

		// Separate yaw drift.
		mju_quatIntegrate(last_quat, s->gyro, DT);
		mju_subQuat(drot, s->quat, last_quat);
		mju_rotVecQuat(pred, drot, last_quat);
		obs->drift+=.045*(pred[2]*tick/(tick + 195.) - obs->drift);
		pred[2]=0;
		f64 corrected[4]={1};
		mju_quatIntegrate(corrected, pred, .021);
		mju_mulQuat(last_quat, corrected, last_quat);
		align_yaw(corrected, obs->half_yaw - .5*obs->drift);

		// Fuse reliable rotations before gyro and encoder updates.
		mju_subQuat(drot, corrected, base);
		f64 R[9];
		mju_quat2Mat(R, base);
		f64 length=hypot(R[7], R[8]) + 1e-7, sine=R[7]/length,
			   cosine=R[8]/length;
		up(P, delta, (Row){[4]=sine, cosine},
		   drot[1]*sine + drot[2]*cosine, 7.06e-6);
		// Reuse transition storage.
		FOR(i,34) {
			int j=i-3, rank=2*(i%2);
			f64 angle=i < 3 ? drot[i] : s->position[j] - q[i+4] - obs->bias[mode(j)];
			f64 speed=(i < 3 ? s->gyro[i] : s->rate[j]) - v[i+3];
			observe(P, delta, i+3, angle, i < 3 ? .00084 : .0000333, F, rank);
			observe(P, delta, NV+i+3, speed, i < 3 ? .01333 : .08333, F, rank+1);
		}
		FOR(i,SIZE) FOR(j,i) P[i][j]=P[j][i];

		// Remove encoder bias and offset subsequent commands.
		f64 dx[NV];
		FOR_DOF(i) {
			dx[i]=delta[i];
			v[i]+=delta[NV+i];
		}
		FOR(i,MODES) obs->bias[i+1]+=delta[BIAS+i];
		FOR(j,29) {
			if (mode(j)) {
				dx[j+6]-=delta[FRICTION+mode(j)];
				m->actuator_biasprm[10*j] =
					-obs->bias[mode(j)]*m->actuator_gainprm[10*j];
			}
		}
		mj_integratePos(m, q, dx, 1);

		// Correct missed support.
		if (gap > 0 && dz > .016 + gap) {
			f64 correction=fmin(gap, .06);
			q[2]-=.7*correction;
			v[2]-=.015*correction/DT;
		}

		// Bound friction increments and total shift in private model.
		obs->log_friction =
			mju_clip(obs->log_friction + mju_clip(delta[FRICTION], -.07,.07), -.7,.7);
		FOR(i,m->ngeom)
			if (m->geom_priority[i]) m->geom_friction[3*i]=.6*exp(obs->log_friction);
		FOR(i,3) {
			f64 offset=mju_clip(obs->com[i] + delta[COM+i], -.12, .12);
			m->body_ipos[54+i]+=offset - obs->com[i];
			obs->com[i]=offset;
		}

	}

	if (expired(stop_at)) return -90;
#if !PALMS
	// Low to high bits: delay (4), age (2), torque reserve (1).
	return obs->lag+16*obs->age+64*(loss[0] + loss[1] < .05);
#else
	return obs->lag;
#endif
}

// Shared estimator ABI.
int estimate(mjModel *m, mjData *d, void *obs, void *rows, f64 *sent,
	     int end, int count, int issued, f64 stop_at) {
	return f(m,d,obs,rows,(f64 (*)[31])sent,end,count,issued,stop_at);
}
