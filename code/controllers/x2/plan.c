#include <math.h>
#include <stdlib.h>
#include <mujoco/mujoco.h>
#include <string.h>
#include <time.h>
#include <stdint.h>

typedef double f64;
typedef float f32;

// X2 whole-body control in MuJoCo joint order.
// Gains fitted in simulation.
// 0..7 pose and rate, 8..10 foot, 11..18 balance and drift, 19..25 input, 26..30 contact,
// 31..36 running, 37..40 shear, friction, slew and saturation.
static const f64 fast_gain[]={
	47.836,2391.5,172.6,20.361,146.04,45.33,.0085857,.010517,
	340.52,525.99,2.6574,
	7409.5,420.71,.97247,1.2838,.31197,15.0,0.1214,.1045,
	9.8865,.079056,1.4786,.1799,.15183,.33399,1.38,
	513.28,.44948,300.0,35.805,.00039096,
	.58357,.72696,.087516,.77928,1.0036,.95996,
	.5491,.49042,.10529,.12595
};
static const f64 reference_gain[]={
	73.81,2287.9,141.46,18.993,198.63,57.198,.004781,.0051869,
	551.16,331.03,2.9234,
	11993.0,848.75,1.1,1.0883,.31342,15.501,.078407,.09411,
	5.2144,.1078,1.4069,.17516,.14583,.47069,1.38,
	830.79,.58339,364.14,35.712,.001268,
	.8,.55,.05,.75,1.2,.85,
	.46,.28,.045,.2
};
static f64 cpu(void) {
	struct timespec t;
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
	return t.tv_sec + t.tv_nsec*1e-9;
}

#define RANGE(i, start, stop) for (int i = (start); i < (stop); i++)
#define FOR(i, n) RANGE (i, 0, n)
#define FOR_DOF(i) FOR (i, V)
// Rows hold q and v errors, constant B, then actions.
#define V 37
#define Q 38
#define U 29
#define X (2 * V + 1)
#define B (X - 1)
#define N 104
#define H 20
#define DT .02
// Drive bias includes the damping sign.
#define KP(j) m->actuator_gainprm[10 * (j)]
#define VBIAS(j) m->actuator_biasprm[10 * (j) + 2]
#define CAP(j) m->actuator_forcerange[2 * (j) + 1]
typedef f32 row[N];
typedef const f64 *Input;
typedef f64 Positions[14][3], Rotations[14][4], Vector[V];
typedef const mjModel *Plant;
typedef struct {
	f64 q[Q], v[V], u[31], desired[U];
	// Dynamics rows become feedback gains.
	_Alignas(32) row F[V];
	row feet[2][6];
	f32 marker[10][3][B+1];
	f64 J[3][V], L[3][V];
} Node;
typedef struct {
	Input q, v, prev;
	const f64 (*p)[3], (*r)[4];
	int turn;
	int wheel;
	f64 press;
	f32 *lift;
	f32 (*tilt)[B+1], (*center)[B+1];
	f64 guard, low, icp[2], locked[2], drift[2], gamma, gain;
} Ref;
typedef struct {
	f64 weight[2], point[2], locked[2], gamma;
} Support;

static inline f64 blend(f64 a, f64 b, f64 weight) {
	return a + weight*(b-a);
}
static f64 unit(f64 x) {
	return fmin(1, fmax(0, x));
}

static f64 fade(f64 x) {
	x=unit(x);
	return x*x*(3 - 2*x);
}

static void geometry(Plant m, mjData *d) {
	mj_kinematics(m, d);
	mj_comPos(m, d);
}
static void momentum(Plant m, mjData *d) {
	geometry(m, d);
	mj_comVel(m, d);
	mj_subtreeVel(m, d);
}

// World vertical component.
static f64 up(Input q) {
	return 1-2*(q[1]*q[1] + q[2]*q[2]);
}

static void support(const Positions *p, const Rotations *r, const Vector *vel, f64 air, Support *s, int len) {
	// Keep the last support through flight.
	f64 tau=.26;
	s+=len-1;
	mju_addScl(s->point, p[len-1][0], vel[len-1], tau, 2);
	mju_zero(s->locked, 2);
	for (int i=len-2; i >= 0; i--) {
		s--;
		f64 point[3]={0}, step[2], sum=0;
		FOR(k,2) {
			int id=3+3*k;
			Input f=p[i][id], q=r[i][id];
			step[k]=mju_dist3(f, p[i+1][id]);
			f64 w=exp(-fmax(f[2] - .09, 0)/.035 - step[k]/.0086);
			sum+=s->weight[k]=w;
			f64 center[3];
			mju_rotVecQuat(center, (f64[]){.03,0,0}, q);
			mju_addTo3(center, f);
			mju_addToScl3(point, center, w);
		}
		f64 alpha=.074;
		if (air) {
			// Estimate support from height.
			f64 g=unit((.22 - fmin(p[i][3][2], p[i][6][2]))/.08);
			f64 b=1/(1 + DT*tau*(9.81/.67)*g);
			tau=(tau + DT)*b;
			alpha+=air*(.926 - b);
		}
		s->gamma=blend(.26, tau, air);
		FOR(k,2) {
			f64 x=sum > .08 ? point[k]/sum : p[i][0][k];
			s->weight[k]/=fmax(.08, sum);
			s->point[k]=blend(s[1].point[k], x, alpha);
			s->locked[k]=blend(s[1].locked[k]*exp(-step[k]/.09), s->weight[k], alpha);
		}
	}
}

static f64 low_support(const Positions p, const Rotations r) {
	// Hands and knees share support.
	f64 z=p[0][2], height=z;
	FOR(b,2) {
		int a=10+3*b;
		height=fmin(height, p[a][2] + .165 - .145*fmax(0., up(r[a])));
	}
	f64 hands=fmin((.38 - height)/.12, (.56 - z)/.12);
	f64 knees=fmin(.82, (.19 - fmin(p[2][2], p[5][2]))/.11);
	return unit(fmax(fmin(hands, 1.44 - z*1.65), knees));
}

static f64 clip(f64 x, f64 a) {
	return fmax(-a, fmin(x, a));
}
static void add(f32 *restrict a, f32 k, const f32 *restrict b) {
	FOR(i,N) a[i]+=k*b[i];
}
static void cost(row *P, const f32 *j, f32 w, int width) {
	FOR(i,width)
		if (j[i]) {
			f32 z=w*j[i];
			FOR(k,width) P[i][k]+=z*j[k];
			P[i][B]+=z*j[B];
		}
}
static void error(Plant m, f32 *x, Input q, Input v, Input q1, Input v1) {
	Vector t;
	mj_differentiatePos(m, t, 1, q, q1);
	FOR_DOF(i) x[i]=t[i], x[V+i]=v1[i] - v[i];
}

// Lower triangle. Parent indices up to 35 allow four-wide padding.
typedef f32 lanes __attribute__((vector_size(32), aligned(1), may_alias));
#define ANCESTOR(j, i) for (int j = m->dof_parentid[i]; j >= 0; j = m->dof_parentid[j])
static inline void solve(Plant m, Vector D[V], f64 *restrict rhs, f64 *restrict x, row *F) {
	for (int i=V; i--;) {
		D[i][i]=1/fmax(1e-10, D[i][i]);
		x[i]=rhs[i]*D[i][i];
		// All chains include the six free axes.
#define ELIMINATE(j) \
	do { \
		f64 a=D[i][j] * D[i][i]; \
		FOR (k, (j | 3) + 1) \
			D[j][k]-=a * D[i][k]; \
		rhs[j]-=a * rhs[i]; \
		if (F) add(F[j], -a, F[i]); \
	} while (0)
		for (int j=m->dof_parentid[i]; j >= 6; j=m->dof_parentid[j])
			ELIMINATE(j);
#pragma GCC unroll 6
		for (int j=6; j--;)
			if (j < i) ELIMINATE(j);
#undef ELIMINATE
		if (F)
			FOR(k,N) F[i][k]*=(f32)D[i][i];
	}
	FOR_DOF(i) {
		lanes z[N/8];
		if (F) memcpy(z, F[i], sizeof z);
		ANCESTOR(j,i) {
			f64 a=D[i][j]*D[i][i];
			x[i]-=a*x[j];
			if (F)
				FOR(k,N/8) z[k]-=(f32)a*((lanes *)F[j])[k];
		}
		if (F) memcpy(F[i], z, sizeof z);
	}
}

// X2 drive speeds, rad/s.
#define LEG_SPEEDS 11.936, 11.936, 11.936, 11.936, 13.087, 15.077
#define ARM_SPEEDS 13.088, 13.088, 15.077, 15.077, 15.077, 4.188, 4.188
static const f64 rated[31]={LEG_SPEEDS, LEG_SPEEDS, 11.936,13.088,13.088,
				 ARM_SPEEDS, ARM_SPEEDS, 6.019,  6.28};

// Travel outside the safe interval.
static inline f64 stop(Plant m, int j, f64 x, f64 scale, f64 pad) {
	Input a=m->jnt_range+2*(j+1);
	f64 margin=(.5 - scale)*(a[1] - a[0]) + pad;
	return x - fmax(a[0] + margin, fmin(x, a[1] - margin));
}
static inline f64 excess(f64 v, int j, f64 fraction) {
	return v - clip(v, fraction*rated[j]);
}

// Taper over the last 10% of rated speed.
void linearize(mjModel *m, mjData *d, f64 *a, f64 *b) {
	f64 *f=m->actuator_forcerange, full[62];
	mju_copy(full, f, 62);
	FOR(i,31) {
		f64 s=d->qvel[6+i]/rated[i];
		f[2*i]*=unit(10*(1 + s));
		f[2*i+1]*=unit(10*(1 - s));
	}
	if (a) mjd_transitionFD(m, d, 1e-6, 0, a, b, NULL, NULL);
	mj_step(m, d);
	mju_copy(f, full, 62);
}

// Implicit Coulomb drag.
static f64 drag(const mjModel *m, int i, f64 v, f64 dt) {
	f64 f=m->dof_frictionloss[i], u=dt*f/fmax(1e-8,m->dof_armature[i]);
	return f/sqrt(v*v+1./12+u*u);
}

static int tick(mjModel *m, mjData *d) {
	// Bound drag. Keep support and stops implicit.
	if (m->opt.disableflags & mjDSBL_FRICTIONLOSS)
		FOR(j,31) {
			int i=j+6;
			m->dof_damping[i]=drag(m,i,d->qvel[i],m->opt.timestep);
		}
	linearize(m, d, NULL, NULL);
	FOR(i,mjNWARNING) if (d->warning[i].number) return 0;
	return 1;
}

// IEEE binary32, safe under fast math.
static uint32_t bits(f32 f) {
	uint32_t value;
	memcpy(&value, &f, sizeof value);
	return value;
}
// Corner velocity at fixed generalized rates, differentiated by pose.
// Pelvis spin uses body axes. A hinge rotates only its downstream chain.
static void sole_rate(f64 y[][18], const f64 j[][V], Input vel, Input x, Input axes, int id) {
	f64 spin[3]={0}, tail[3];
	FOR(k,3) tail[k]=vel[k]-x[k];
	int start=id==7 ? 6 : 12;
	RANGE(a,3,start+6) {
		if (a>=6 && a<start) continue;
		if (a==start) FOR(k,3) RANGE(b,3,6) tail[k]-=j[k][b]*x[b];
		Input e=axes+6*a;
		FOR(k,3) {
			int p=(k+1)%3, q=(k+2)%3;
			y[k][a]=e[p]*tail[q]-e[q]*tail[p];
			if (a>=6) y[k][a]+=spin[p]*j[q][a]-spin[q]*j[p][a];
		}
		FOR(k,3) {
			spin[k]+=e[k]*x[a];
			if (a>=6) tail[k]-=j[k][a]*x[a];
		}
	}
}

// Hold the 104-f32 accumulator in 13 vectors across all DOFs.
static inline void product(row dest, const f32 *coeff, row *source, row *cols, int col, const f32 *init,
			   int width) {
	lanes x[N/8]={0};
	if (init) {
		FOR(k,5) x[k]=((const lanes *)init)[k];
		x[4][5]=x[4][6]=x[4][7]=0;
		x[9][2]=init[B];
	}
	FOR_DOF(i) {
		f32 a=cols ? cols[i][col] : coeff[i];
		const lanes *b=(const lanes *)source[i];
		FOR(k,width) x[k]+=a*b[k];
	}
	memcpy(dest, x, sizeof(row));
}
// Pose and rate terms share the momentum sums.
static __attribute__((noinline)) void flow(const int *parent, Input axes, Vector M[V], Input v, Input x, row F[V]) {
	typedef f64 pair __attribute__((vector_size(16)));
	pair w[V][3]={0}, t[V][3]={0}, u[V];
	for (int i=V; i-->3;) {
		u[i]=(pair){v[i]-x[i],x[i]};
		FOR(k,3) {
			t[i][k]+=M[k][i]*u[i];
			t[i<6 ? i-1 : parent[i]][k]+=t[i][k];
		}
	}
	row r[3]={0};
	f32 h[3][V]={0};
	RANGE(i,3,V) {
		pair *b=w[i<6 ? i-1 : parent[i]], *s=t[i<6 ? 3 : i];
		Input a=axes+6*i;
		FOR(k,3) {
			w[i][k]=b[k]+a[k]*u[i];
			int p=(k+1)%3, q=(k+2)%3;
			pair y=a[p]*s[q]-a[q]*s[p];
			if (i>=6) y+=b[p]*M[q][i]-b[q]*M[p][i];
			r[k][i]=y[0];
			f64 g=2*y[1];
			if (i<6) RANGE(j,3,6)
				g+=x[j]*(axes[6*j+p]*M[q][i]-axes[6*j+q]*M[p][i]
					-a[p]*M[q][j]+a[q]*M[p][j]);
			h[k][i]=-DT*g;
		}
	}
	FOR(k,3) product(r[k],h[k],F,NULL,0,r[k],13);
	f32 scale=.5/M[0][0];
	FOR_DOF(i) {
		f32 a=scale*F[i][V], b=scale*F[i][V+1], c=scale*F[i][V+2];
		// Preserve rounding at the tail.
		FOR(j,N-8) F[i][j]+=a*r[0][j]+b*r[1][j];
		FOR(j,N-8) F[i][j]+=c*r[2][j];
		RANGE(j,N-8,N) F[i][j]=a*r[0][j]+b*r[1][j]+(F[i][j]+c*r[2][j]);
	}
}

static int advance(mjModel *m, mjData *d, Node *n, Input K, int exact, int wheel, f64 mu, int sample,
		   f64 support, f64 prone) {
	row *F=n->F;
	memset(F, 0, sizeof(n->F));
	if (exact) {
		// Reuse geometry, inertia and bias from implicitfast.
		mju_copy(d->ctrl, n->u, 31);
		mju_zero(d->qacc_warmstart, V);
		if (!tick(m, d)) return 0;
	} else {
		geometry(m, d);
		mj_comVel(m, d);
		mj_makeM(m, d);
		mj_rne(m, d, 0, d->qfrc_bias);
	}
	Vector M[V], D[V], drive, x;
	mj_fullM(m, d, *M);
	// Shift pelvic momentum to COM every .1 s.
	if (sample) {
		f64 arm[3];
		mju_sub3(arm, d->xpos+3, d->subtree_com+3);
		mju_scl(*n->J, *M, 1/m->body_subtreemass[1], 2*V);
		mju_mulMatMat(*n->L, d->xmat+9, M[3], 2, 3, V);
		FOR(k,2)
			FOR_DOF(i) n->L[1-k][i]+=(1-2*k)*(arm[2]*M[k][i] - arm[k]*M[2][i]);
	}
	mju_copy(x, n->v, V);
	mju_mulMatVec(drive, *M, x, V, V);
	FOR_DOF(i) {
		FOR_DOF(j) F[i][V+j]=M[i][j];
		drive[i]-=DT*d->qfrc_bias[i];
		if (i < 6) continue;
		M[i][i]+=DT*drag(m,i,n->v[i],DT);
		f64 gap=stop(m, i-6, n->q[i+1] + DT*.6*n->v[i], .5, 0);
		if (gap) {
			f64 k=i <= 17 ? 1.2 : .5;
			M[i][i]+=k;
			drive[i]+=k*(.6*n->v[i] - gap/DT);
			F[i][i]-=k/DT;
		}
	}
	// Sample soles first, then limb capsules.
	f64 J[64][3][V], point[64][3], force[V][2]={0}, shear[V][3]={0}, load[V];
	if (support) memset(load+6, 0, U*sizeof(f64));
	int ids[64], count=0, nfoot=0;
	int end=n->q[2] < .61 || wheel ? m->ngeom : 1;
	for (int g=-1; g < end && count <= 62; g++) {
		int foot=g < 1, id=foot ? 14+7*g : m->geom_bodyid[g];
		if (!foot && (id == 7 || id == 14 || !m->geom_contype[g])) continue;
		Input p=foot ? d->xpos+3*id : d->geom_xpos+3*g;
		Input R=foot ? d->xmat+9*id : d->geom_xmat+9*g;
		f64 h=foot ? 0 : m->geom_size[3*g+1];
		FOR(c,foot ? 4 : h ? 2 : 1) {
			f64 *pt=point[count];
			if (foot) {
				mju_mulMatVec3(pt, R, (f64[3]){c%2 ? .13 : -.055, c < 2 ? .044 : -.044, -.073});
				mju_addTo3(pt, p);
			} else {
				FOR(k,3) pt[k]=p[k] + (c ? h : -h)*R[3*k+2];
				pt[2]-=m->geom_size[3*g];
			}
			if (pt[2] > (foot ? .1 : .045)) continue;
			mj_jac(m, d, *J[count], NULL, pt, id);
			ids[count++]=id;
			nfoot+=foot;
		}
	}
	Vector f, damp, cap, drag;
	RANGE(i,6,V) {
		int j=i-6;
		f64 kp=DT*KP(j), kd=-DT*VBIAS(j), v=n->v[i];
		drag[i]=.35*kd + .004*kp;
		damp[i]=.65*kd + .004*kp;
		f[i]=kp*(n->u[j] - n->q[i+1]) - drag[i]*v;
		cap[i]=DT*CAP(j);
		if (f[i]*v > 0) cap[i]*=unit(10*(1 - fabs(v)/rated[j]));
	}
	FOR(iter,4) {
		int last=iter == 3;
		Vector rhs;
		mju_copy(rhs, drive, V);
		// Update forces at the implicit velocity.
		if (last && !exact) {
			Vector predicted;
			mju_copy(d->qvel, x, V);
			mj_comVel(m, d);
			mj_rne(m, d, 0, predicted);
			FOR_DOF(i) rhs[i]+=1.0*DT*(d->qfrc_bias[i] - predicted[i]);
		}
		memcpy(D, M, sizeof(M));
		RANGE(i,6,V) {
			f64 ratio=fmin(1., cap[i]/(fabs(f[i] - damp[i]*x[i]) + 1e-6));
			D[i][i]+=ratio*damp[i];
			rhs[i]+=ratio*f[i];
			if (last) {
				f64 gain=ratio*blend(1, ratio, K[40]), spring=gain*(DT*KP(i-6));
				F[i][V+i]-=gain*drag[i];
				F[i][i]-=spring;
				if (i < U+6) F[i][X+i-6]=spring;
			}
		}
		// Batch contact speeds.
		f64 speeds[64][3];
		mju_mulMatVec(*speeds, **J, x, 3*count, V);
		FOR(c,count) {
			f64 *vel=speeds[c], (*j)[V]=J[c];
			int id=ids[c], foot=c < nfoot;
			f64 cs=foot ? K[28] : fmin(1350., 220. / m->body_invweight0[2*id]);
			f64 rate=foot ? K[29] : 26;
			// Smooth contact with slip.
			f64 y=vel[2] + rate*point[c][2];
			f64 e=sqrt(y*y + K[30]);
			f64 normal=cs*(e-y);
			if (!last && normal < .5) continue;
			f64 k=normal/e;
			f64 t=fmin(K[26], (foot ? mu : .74)*normal/sqrt(.0001 + vel[0]*vel[0] + vel[1]*vel[1]));
			f64 slip=t < K[26] && normal > 1 ? K[37]/e : 0;
			int corner=foot;
			f64 yq[3][18]={{0}};
			if (last && corner) sole_rate(yq, j, vel, x, d->cdof, id);
			// Restore the longitudinal tangent of sliding friction.
			f64 slide=last && support && !foot && t<K[26] && normal>1 ?
			              support*prone*DT*t/(.0001+vel[0]*vel[0]+vel[1]*vel[1]) : 0;
			for (int i=id == 1 ? 5 : m->body_dofadr[id]; i >= 0; i=m->dof_parentid[i]) {
				f64 a=DT*t*j[0][i], h=DT*t*j[1][i], z=DT*k*j[2][i];
				rhs[i]+=DT*j[2][i]*(normal + k*vel[2]);
				FOR(l,i+1) D[i][l]+=a*j[0][l] + h*j[1][l] + z*j[2][l];
				if (slide) {
					f64 v=j[0][i]*vel[0]+j[1][i]*vel[1];
					f64 g=slide*v;
					FOR(l,i+1) D[i][l]-=g*(vel[0]*j[0][l]+vel[1]*j[1][l]);
					rhs[i]-=g*(vel[0]*vel[0]+vel[1]*vel[1]);
				}
				if (last) {
					FOR(l,2) force[i][l]+=DT*normal*j[l][i];
					// Project normal and shear on the hinge.
					if (support && i >= 6 && i < 6 + U)
						load[i]+=normal*j[2][i] - t*(vel[0]*j[0][i] + vel[1]*j[1][i]);
					if (corner) {
						// Lever derivative for the current tangential force.
						shear[i][0]+=DT*t*j[2][i]*vel[1];
						shear[i][1]-=DT*t*j[2][i]*vel[0];
						shear[i][2]+=DT*t*(j[1][i]*vel[0]-j[0][i]*vel[1]);
					}
					z-=slip*(a*vel[0] + h*vel[1]);
					FOR(l,foot ? 18 : V) {
						F[i][l]-=rate*z*j[2][l];
						if (corner) F[i][l]-=z*yq[2][l] + a*yq[0][l] + h*yq[1][l];
					}
				}
			}
		}
		if (last) {
			// Combine normal load and gravity before differentiating.
			RANGE(b,3,V) {
				// First mass rows give linear momentum.
				FOR(l,2) force[b][l]-=9.81*DT*M[l][b];
				for (int a=b; a >= 3; a=m->dof_parentid[a]) {
					f64 k=d->cdof[6*a]*force[b][1] - d->cdof[6*a+1]*force[b][0];
					k+=mju_dot3(d->cdof+6*a, shear[b]);
					F[a][b]+=k;
					if (a != b) F[b][a]+=k;
				}
			}
		}
		solve(m, D, rhs, x, last ? F : NULL);
		if (last) flow(m->dof_parentid,d->cdof,M,n->v,x,F);
	}
	// Center only the effort penalty on a fraction of the estimated
	// holding torque. Limit the shift under impact or weak wrist support.
	if (support)
		FOR(j,U) {
			f64 hold=d->qfrc_bias[j+6] - load[j+6];
			n->desired[j]+=.65*support*clip(hold/KP(j), fmin(.3, .4*CAP(j)/KP(j)));
		}
	if (!exact) {
		// End at the last valid state.
		if (bits(mju_dot(x, x, V)) > bits(4096.f)) return 0;
		mju_copy(d->qvel, x, V);
		mj_integratePos(m, d->qpos, x, DT);
	}
	return 1;
}
// For a body-frame error, the next angle perturbation is A dq + dt J dv'.
// A is the inverse incremental rotation and J the right Jacobian. The usual
// pullback below already adds dt dv', so first apply [A, dt (J - A)].
static void transport(const Node *n, row *P) {
	f64 angle[3], a[9], j[9];
	mju_subQuat(angle, n[1].q + 3, n->q+3);
	mjd_quatIntegrate(angle, 1, a, j, NULL);
	f32 R[9], D[9];
	FOR(k,9) {
		R[k]=a[k];
		D[k]=DT*(j[k] - a[k]);
	}
	// Apply the same column product on both sides of the Hessian.
#define DOT_COLUMN(A, k) ((A)[k] * x + (A)[(k) + 3] * y + (A)[(k) + 6] * z)
	FOR(i,B) {
		f32 *p=P[i] + 3, x=p[0], y=p[1], z=p[2];
		FOR(k,3) {
			p[k]=DOT_COLUMN(R, k);
			p[V+k]+=DOT_COLUMN(D, k);
		}
	}
	FOR(i,X) {
		f32 x=P[3][i], y=P[4][i], z=P[5][i];
		FOR(k,3) {
			P[3+k][i]=DOT_COLUMN(R, k);
			P[V+3+k][i]+=DOT_COLUMN(D, k);
		}
	}
#undef DOT_COLUMN
}


// Protect the chest while load passes from hands to feet.
static int lift_row(f32 *a, Input j, Input v, f64 z, f64 want, f64 lead) {
	f64 e=z + lead*mju_dot(j,v,V) - want + .035;
	if (e >= 0) return 0;
	FOR_DOF(k) {
		a[k]=j[k];
		a[k+V]=lead*j[k];
	}
	a[B]=fmax(-.12,e);
	return 1;
}


// Preserve rotation through first landing, along the reference turn axis.
static int turn_row(f32 *a, const f64 L[3][V], Input v, Input goal, Input q) {
	f64 u[3], e=.07;
	mju_rotVecQuat(u,goal+3,q);
	f64 rate=hypot(u[0],u[1]);
	if (rate<1) return 0;
	FOR_DOF(k) {
		f64 j=(u[0]*L[0][k]+u[1]*L[1][k])/(30*rate);
		e+=j*(v[k]-goal[k]);
		a[k+V]=j;
	}
	a[B]=fmax(-.35,e);
	return e<0;
}

// Float Riccati values, f64 trajectories.
static int backward(Plant m, Node *n, const Node *map, Ref ref, row *P, int last, int stage, Input K) {
	int first=!stage;
	row *F=n->F;
	f64 low=ref.low;
	int adjacent=first && ref.guard && low < .15;
	if (last) memset(F[U], 0, sizeof(row));
	_Alignas(64) row G[V];

	if (!last) {
		// Hold alternate upper-body targets late in these motions.
		int drives=((ref.guard && !low && stage > 6) || (ref.wheel && stage > 8)) && (stage & 1) ? 12 : U;

		transport(n, P);
		if (first) {
			// Only actions vary at the initial state.
			FOR_DOF(i) {
				f32 *a=P[i], *b=P[i+V];
				lanes z[4]={0};
				FOR_DOF(j) {
					f32 c=b[j+V] + .02f*(a[j+V] + b[j] + .02f*a[j]);
					FOR(k,4) z[k]+=c*((lanes *)F[j])[9+k];
				}
				memcpy(G[i] + 72, z, sizeof(z));
				G[i][B]=b[B] + .02f*a[B];
			}
			RANGE(i,X,N) {
				lanes z[4]={0};
				FOR_DOF(j)
					FOR(k,4) z[k]+=F[j][i]*((lanes *)G[j])[9+k];
				memcpy(P[i] + 72, z, sizeof(z));
			}
		} else {
			// Fold integration into [A, C, gradient]. Reuse position rows for A.
			FOR_DOF(i) {
				f32 *a=P[i], *b=P[i+V];
				FOR_DOF(j) {
					b[j]+=.02f*a[j];
					b[j+V]+=.02f*(a[j+V] + b[j]);
					a[j+V]=b[j];
				}
				b[B]+=.02f*a[B];
				product(G[i], b+V, F, NULL, 0, b, 13);
			}
			RANGE(i,V,B) product(P[i], NULL, G, F, i, NULL, 10);
			RANGE(i,X,X + drives) product(P[i], NULL, G, F, i, NULL, 13);
			{
				// L is the position block of F, with zero horizontal columns. Add W + W'
				// for W = L' (A + C L / 2). Column V holds the full gradient.
				_Alignas(32) f32 W[V][40]={0};
				FOR_DOF(i) {
					G[i][V]=G[i][B];
					FOR_DOF(j) G[i][j]=.5f*(G[i][j] + P[i][j+V]);
				}
				FOR_DOF(j)
					FOR(k,5) ((lanes *)W[2])[k]+=F[j][2]*((lanes *)G[j])[k];
				for (int i=3; i < V; i+=2) {
					lanes z[2][5]={0};
					FOR_DOF(j)
						FOR(t,2)
							FOR(k,5) z[t][k]+=F[j][i+t]*((lanes *)G[j])[k];
					memcpy(W+i, z, sizeof(z));
				}
				FOR_DOF(i) {
					FOR_DOF(j) P[i][j]+=W[i][j] + W[j][i];
					P[i][B]+=W[i][V];
					RANGE(j,V,B) P[i][j]=P[j][i];
				}
			}
		}
		FOR(i,drives) {
			int k=i+X;
			// Regularize damping-compensated effort.
			f32 w=fminf(2.65, KP(i)/CAP(i)), *u=P[k];
			if (ref.prev) {
				f64 beta=(first ? 1.75 : 1.)*blend(low, 1, K[39])*(22*w*w + 1.8);
				u[k]+=beta;
				f64 center=adjacent && i < 15 ? 1/(.68 + .18*low) : 1.;
				u[B]+=beta*(n->u[i] - ref.prev[i])*center;
				if (stage == 1) F[U][i]=beta;
			}
			f64 next=adjacent ? n[1].F[U][i] : 0;
			if (next > 0) {
				u[k]+=next;
				u[B]+=next*(n->u[i] - n[1].u[i] - n[1].F[i][B]);
			}
			f64 penalty=(K[19]*w*w + K[20])*(1 + 1.2*low);
			u[k]+=K[21]*penalty;
			u[B]+=penalty*(n->u[i] - n->desired[i]);
		}
		if (drives < U) memset(n->F + drives, 0, (U - drives)*sizeof(*n->F));
		if (first) {
			// Eliminate only the drive columns and constant term.
			for (int k=N-1; k >= X; k--) {
				if (bits(P[k][k]) - 0x00800000u >= 0x7f000000u) return 0;
				f32 inv=-1/P[k][k];
				RANGE(i,72,N) P[k][i]*=inv;
				RANGE(i,X,k) {
					f32 a=P[i][k];
					RANGE(j,72,N) P[i][j]+=a*P[k][j];
				}
			}
			FOR(i,U) {
				f32 z=P[X+i][B];
				FOR(j,i) z+=P[X+i][X+j]*F[j][B];
				if ((bits(z) & 0x7f800000u) == 0x7f800000u) return 0;
				F[i][B]=z;
			}
			return 1;
		}
		// Use unscaled and scaled pivots to avoid another matrix.
		for (int k=X + drives-1; k >= X; k--) {
			if (bits(P[k][k]) - 0x00800000u >= 0x7f000000u) return 0;
			memcpy(G[k-X], P[k], X*sizeof(f32));
			f32 inv=-1/P[k][k];
			FOR(i,N) P[k][i]*=inv;
			RANGE(i,X,k) add(P[i], P[i][k], P[k]);
		}
		{
			// Update rows in pairs, using symmetry for rows 40 and above.
#define UPDATE_PAIR(col) do { \
				FOR (r, 2) \
					memcpy(z[r], P[i + r] + 8 * (col), sizeof z[r]); \
				FOR (j, drives) \
					FOR (r, 2) \
						FOR (k, 5) \
							z[r][k]+=G[j][i + r] * ((const lanes *)P[X + j])[(col) + k]; \
				FOR (r, 2) \
					memcpy(P[i + r] + 8 * (col), z[r], sizeof z[r]); \
			} while (0)
			for (int i=0; i < B; i+=2) {
				lanes z[2][5];
				UPDATE_PAIR(5);
				if (i >= 40) continue;
				UPDATE_PAIR(0);
			}
#undef UPDATE_PAIR
			RANGE(i,40,B)
				FOR(j,40) P[i][j]=P[j][i];
		}
		FOR(i,drives) {
			f32 *a=P[X+i];
			lanes z[10];
			memcpy(z, a, sizeof(z));
			FOR(j,i)
				FOR(k,10) z[k]+=a[X+j]*((const lanes *)n->F[j])[k];
			memcpy(n->F[i], z, sizeof(z));
			int invalid=0;
			FOR(j,X)
				invalid |= (bits(F[i][j]) & 0x7f800000u) == 0x7f800000u;
			if (invalid) return 0;
		}
	} else
		memset(P, 0, B*sizeof(row));

	row x={0};
	error(m, x, ref.q, ref.v, n->q, n->v);
	FOR(k,2) x[k]-=ref.drift[k];
	// Same groups for q and v.
	const f64 scale[]={ref.guard ? 20 : 9,0,4,1.8,1.5,3};
	FOR(i,B) {
		int j=i%V, g=(j >= 2) + (j >= 3) + (j >= 6) + (j >= 18) + (j >= 21);
		f32 w=K[g]*(1 + scale[g]*low);
		if (i >= V) w*=K[6+(j >= 6)];
		P[i][i]+=w;
		P[i][B]+=x[i]*w;
	}
	if (low)
		FOR(b,10)
			FOR(k,3) {
				const f32 *a=n->marker[b][k];
				if (!ref.guard) {
					cost(P, a, low*300, V);
					continue;
				}
				// Integrate local errors for 90 ms.
				const f32 first_moment=.045f, second_moment=.0027f;
				f32 speed=0, w=low*545;
				RANGE(j,6,U+6) speed+=a[j]*x[V+j];
				// The upper limbs need two blocks.
				int start=b < 4 ? 6+6*(b%2) : 18;
				RANGE(i,start,b < 6 ? start+8 : 35)
					if (a[i]) {
						f32 z=w*a[i], *p=P[i], *v=P[i+V];
						FOR(block,1 + (b >= 6)) {
							int j=block ? (b == 6 ? 26 : 27) : start;
							lanes h=z * *(const lanes *)(a+j);
							*(lanes *)(p+j)+=h;
							*(lanes *)(p+V+j)+=first_moment*h;
							*(lanes *)(v+j)+=first_moment*h;
							*(lanes *)(v+V+j)+=second_moment*h;
						}
						p[B]+=z*(a[B] + first_moment*speed);
						v[B]+=z*(first_moment*a[B] + second_moment*speed);
					}
			}
	if (ref.center) FOR(k,2) {
		f32 *r=ref.center[k];
		cost(P,r,ref.press*920*low*low/(1+30*r[B]*r[B]),V);
	}
	if (ref.tilt)
		FOR(k,3) cost(P, ref.tilt[k], low*185, 21);
	if (ref.lift) cost(P,ref.lift,4300,B);
	if (stage && ref.turn && up(ref.r[7])<.55 &&
	    fmin(ref.p[10][2],ref.p[13][2])<.38 && fmin(ref.p[3][2],ref.p[6][2])<.74) {
		row r={0};
		if (turn_row(r,map->L,n->v,ref.v,ref.q+3)) cost(P,r,185,B);
	}
	// Penalize projected travel near joint stops.
	RANGE(i,6,U+6) {
		// Stay below the torque taper.
		f64 v=n->v[i], dv=excess(v, i-6, .875);
		if (dv) {
			P[V+i][V+i]+=1;
			P[V+i][B]+=dv;
		}
		f64 lead=.024*(1 - low);
		f64 gap=stop(m, i-6, n->q[i+1] + lead*v, .48 - .044*low, 0);
		if (gap) {
			row r={0};
			r[i]=1;
			r[i+V]=lead;
			r[B]=gap;
			cost(P, r, 1400-1220*low, B);
		}
	}
	FOR(b,2)
		FOR(k,6)
			cost(P, n->feet[b][k], k >= 3 ? K[10] : K[k == 2 ? 8 : 9]*(1 - .62*low), 18);
	// Foot separation ignores common drift.
	if (ref.guard && low < .10) {
		f64 v[3];
		mju_sub3(v, ref.p[3], ref.p[6]);
		f64 distance=mju_normalize3(v);
		// Test both ends of the sole.
		f64 margin=.134;
		f64 moment[2][3];
		FOR(b,2) {
			f64 dx[3], axis[3];
			Input rotation=ref.r[3+3*b];
			int sign=1-2*b;
			mju_rotVecQuat(axis, (f64[]){1,0,0}, rotation);
			f64 reach=sign*mju_dot3(axis, v);
			mju_rotVecQuat(dx, (f64[]){reach > 0 ? -.046 : .12,0,-.05}, rotation);
			margin-=sign*mju_dot3(dx, v);
			mju_cross(moment[b], dx, v);
		}
		f64 gap=fmin(.94*distance, margin);
		row j={0};
		j[B]=gap - distance;
		FOR(k,3) {
			add(j, v[k], n->feet[1][k]);
			add(j, -v[k], n->feet[0][k]);
		}
		FOR(b,2)
			FOR(k,3) add(j, (2*b - 1)*moment[b][k], n->feet[b][3+k]);
		f64 rate=0;
		RANGE(k,6,18) rate+=j[k]*n->v[k];
		// Brake only excess closing speed.
		if (gap >= .06 && rate > 0 && stage <= 7) {
			f64 limit=sqrt(150*fmax(0, -j[B]) + .25);
			if (rate > limit) {
				row brake={0};
				RANGE(k,6,18) brake[V+k]=.04*j[k];
				brake[B]=.04*fmin(3., rate - limit);
				cost(P, brake, 3600, V+18);
			}
		}
		j[B]+=.014*fmax(0, rate);
		if (j[B] > 0 && gap >= .06) cost(P, j, 6800, 18);
	}
	// Terminal capture with angular momentum.
	FOR(k,2) {
		Input J=map->J[k], L=map->L[1-k];
		row j={0};
		// Share the momentum map.
		f64 base=ref.icp[k] + ref.drift[k];
		FOR_DOF(i) {
			f64 spin=(1-2*k)*L[i];
			base+=J[i]*x[i] - ref.gamma*(J[i] + spin/30)*ref.v[i];
			j[i]=J[i];
			j[i+V]=K[15]*(J[i] + spin/K[16]);
			j[B]+=j[i]*x[i] + j[i+V]*x[i+V];
		}
		j[B]-=ref.gain*base;
		FOR(b,2) add(j, -K[13]*ref.locked[b], n->feet[b][k]);
		cost(P, j, K[last ? 11 : 12]*(1 - .73*low), B);
	}
	return 1;
}

// Initial vertical reaction.
// Use start-of-tick geometry.
static void support_load(Plant m, mjData *d, f64 *load, int sub) {
	FOR(i,d->ncon) {
		const mjContact *c=d->contact + i;
		if (c->geom[0] && c->geom[1]) continue;
		int id=m->geom_bodyid[c->geom[0] + c->geom[1]];
		if (id != 7 && id != 14) continue;
		f64 force[6];
		mj_contactForce(m, d, i, force);
		mj_applyFT(m, d, (f64[]){0, 0, force[0]/sub}, NULL, c->pos, id, load);
	}
}

// Extend within torque, speed and travel limits.
static void extend(Plant m, Node *n, f64 *u, int j, f64 torque) {
	f64 sign=j%6 == 3 ? -1 : 1;
	f64 room=fmax(0, sign*torque), rate=0;
	FOR(i,2) {
		f64 q=n[i].q[7+j], v=n[i].v[6+j], w=sign*v;
		f64 extra=CAP(j)*unit(10*(1 - w/rated[j]));
		f64 used=sign*(KP(j)*(*u - q) + VBIAS(j)*v);
		f64 gap=sign*(m->jnt_range[2*(j+1)+(sign > 0)] - q);
		f64 safe=unit((gap - .02 - .012*fmax(0, w))/.07);
		room=fmin(room, fmin(.22*extra*safe, extra - used));
		rate+=.5*w;
	}
	*u+=sign*fmax(0, room)*unit((rate+6)/5)/KP(j);
}

// Replay the estimated queue, first target backfilled.
static int replay(mjModel *m, mjData *d, Input sent, int count, int lag, f64 stop_at) {
	if (count)
		FOR(k,lag) {
			if (cpu() > stop_at) return -1;
			int n=count - (lag - k+3)/4;
			mju_copy(d->ctrl, sent+31*(n < 0 ? 0 : n), 31);
			if (!tick(m, d)) return 0;
		}
	return 1;
}

// Mirror ten channels in drive order.
static void symmetric(f64 *u, Input a) {
	// Signed one-based indices.
	static const int pair[31]={1,8,9,2,3,10,1,-8,       -9,2,3,-10,
				     0,4,0,5,7,0,  6, [22]=5,-7,0,6};
	FOR(i,31) {
		int j=pair[i];
		u[i]=j > 0 ? a[j-1] : j ? -a[-j-1] : 0;
	}
}

// Load one palm in inversion.
static void palms(mjModel *m, mjData *d, f64 *u, int count) {
	momentum(m, d);
	f64 a[2], b[2], *R=d->xmat+9*18;
	FOR(k,2)
		a[k]=d->subtree_com[3+k] - d->xpos[102+k] + .135*d->subtree_linvel[3+k] +
		       .012*(1-2*k)*d->subtree_angmom[4-k];
	FOR(k,2) b[k]=a[0]*R[k] + a[1]*R[k+3];
	f64 x=clip(b[0] + .07, .16), y=clip(b[1], .16);
	symmetric(u, (f64[10]){-.29 - 3.74*x, .39 - 1.93*x, .36, -.11});
	u[14]=3.16*y;
	FOR(i,2) {
		int s=1-2*i, j=15+7*i, hand=j+10;
		f64 e=0, *w=d->xpos+3*hand;
		// Spread the wrists before pressing up.
		if (count >= 25) {
			f64 *r=d->xmat+9;
			f64 lateral =
			    (r[0]*(w[1] - d->qpos[1]) - r[3]*(w[0] - d->qpos[0]))/fmax(1e-6, hypot(r[0], r[3]));
			e=fmax(-.04, fmin(.12, .475 + s*lateral));
		}
		f64 arm[]={-1.71 + 1.74*s*y - 6.29*x - e,
				s*(1.81 - .5*x) - 2.38*y - 8*s*e,
				.74*s - 2*s*e,
				-.87 + 8*e,
				.18*s,
				.32,
				.67*s};
		f64 f=.05*fmin(250, fmax(0, -54-1733*b[0] + s*856*b[1]));
		f64 tip[3], J[3][V];
		FOR(k,3) tip[k]=w[k] - .151*d->xmat[hand*9+3*k+2];
		mj_jac(m, d, *J, NULL, tip, hand);
		FOR(k,7) {
			f64 z=arm[k];
			if (k < 4) z+=.35*(z-d->qpos[j+k+7]);
			z-=f*J[2][j+k+6];
			u[j+k]=k < 5 ? z : count ? .5*(d->ctrl[j+k] + z) : .35*z;
		}
	}
}

// Keep a joint margin.
static void bound(Plant m, f64 *pose, f64 *speed) {
	FOR(j,U) {
		f64 scale=j < 12 ? .48 : j < 15 ? .455 : .443;
		f64 x=pose[j+7];
		pose[j+7]-=stop(m, j, x, scale, 0);
		if (speed && stop(m, j, x, scale, 1e-12)*speed[j+6] > 0) speed[j+6]=0;
	}
}

static f64 half_yaw(Plant m, mjData *d) {
	mj_kinematics(m, d);
	return .5*atan2(d->xmat[12], d->xmat[9]);
}

// Invalidate only the trajectory.
void invalidate(Node *plan) {
	plan[H+1].q[2]=0;
}

int run(mjModel *m, mjData *d, Node *plan, f64 *out, Input angles, f64 *sent, Input q, Input v, Input p,
	Input r, Input l, int lag, int count, int len, int palms_start, int initial_len, f64 stop_at) {
	// One deadline for emergency exit only.
	if (!palms_start) {
		m->opt.jacobian=mjJAC_SPARSE;
		m->opt.ls_iterations=12;
		m->opt.disableflags |= mjDSBL_FRICTIONLOSS;
	}
	// Allow early contact convergence.
	m->opt.iterations=5;
	m->opt.disableflags |= mjDSBL_ISLAND | mjDSBL_MIDPHASE;
	f64 target[51][Q];
	Rotations rot[51];

	// Ankles 3, 6. Torso 7. Wrists 10, 13. Extra node stores
	// launch time, heading, active horizon, gait and support flags.
	f64 *mem=plan[H+1].q;
	if (cpu() > stop_at) goto late;
	// Build reserve over twelve commands.
	int age=lag/16%4;
	f64 weak=lag >= 64 ? .13*unit((count-2)/12.) : 0;
	lag %= 16;
	f64 ratio=120*(1 - weak)/CAP(0);
	FOR(j,U) {
		KP(j)*=ratio;
		m->actuator_biasprm[10*j+1]=-KP(j);
		VBIAS(j)*=ratio;
		CAP(j)*=ratio;
		m->actuator_forcerange[2*j]=-CAP(j);
	}
	if (palms_start) {
		int ok=replay(m, d, sent, count, age + lag - (count < 88 && lag), stop_at);
		if (ok < 0) goto late;
		if (!ok) return -89;
		if (count < 88)
			palms(m, d, out, count);
		else {
			// Express the measured state relative to the support heading.
			f64 a=-half_yaw(m, d), z[]={cos(a), 0, 0, sin(a)};
			mju_mulQuat(d->qpos+3, z, d->qpos+3);
			mju_rotVecQuat(d->qvel, d->qvel, z);
			mju_zero(d->qpos, 2);
		}
		return count-88;
	}

	// Both feet share friction.
	f64 mu=m->geom_friction[3*m->body_geomadr[7]];

	lag=count < 2 || (count < 5 && lag < 3) ? (age ? 4 : 1) : lag;
	Input torso=r+28;
	// Cue holds negative prep expiry or positive launch tick.
	int cue=mem[0];
	// Fast two-foot start, crouch until inversion is visible.
	if (cue < 0 ? cue > -count : count - cue > 44) cue=mem[1]=mem[3]=mem[21]=0;
	int seek=cue <= 0 && len >= 36;
	if (seek && mju_dot(v, v, 6) < .0144 && fmax(p[11], p[20]) < .12 && up(torso) < .94 &&
	    fmax(p[473], p[482]) > .12 && hypot(q[30*Q] - q[0], q[30*Q+1] - q[1]) > .95) {
		// A raised-arm sprint with a small vertical split can approach on foot.
		if (!mem[3]) {
			int streak=0;
			mem[32]=mem[33]=0;
			FOR(i,len) {
				Input a=p+42*i, w=v+V*i;
				streak=hypot(w[0],w[1])>1.5 && fmin(a[32],a[41])>a[23]+.2 &&
					fabs(a[11]-a[20])<.2 ? streak+1 : 0;
				if (streak>=5) {
					mem[32]=1;
					break;
				}
			}
		}
		mem[3]=1;
		cue=-count-23;
	}
	int front=mem[3], inversion=0;
	int banks=0, peak_bank=-1;
	// Wait one tick when long-flight descent enters view.
	if (front && !mem[21] && cue == count+33 && len > 47 && fmin(p[42*47+11], p[42*47+20]) > .42) {
		cue++;
		mem[21]=1;
	}
	int span=mju_min(len, 42);
	f64 tallest=0;
	f64 slide=0, peak=0;
	int end=mju_min(13, len-1);
	f64 duration=DT*mju_max(1, end), travel[2];
	FOR(k,2) travel[k]=(q[end*Q+k] - q[k])/duration;
	f64 horizontal=hypot(travel[0], travel[1]);
	f64 minimum=front ? -.42 : -.58, height=0;
	FOR(i,len) {
		Input a=p+i*42, w=v+i*V;
		f64 tilt=up(torso + i*56), h=fmin(a[11], a[20]), chest=a[23];
		tallest=fmax(tallest, chest);
		f64 speed=hypot(w[0], w[1]);
		// A sliding support foot calls for braking.
		if (i < span) {
			Input feet=l+i*42;
			slide+=fmin(speed, fmin(mju_norm3(feet+9), mju_norm3(feet+18)));
		}
		if (i >= end) {
			Input t=q+i*Q, u=t - end*Q;
			peak=fmax(peak, hypot(t[0] - u[0], t[1] - u[1])/duration);
		}
		height=fmax(height, h);
		// Inverted, palms clear, roll exceeds pitch.
		if (front && cue < 0 && tilt < -.42 && chest > .8 && h > .51 && fmin(a[32], a[41]) > .25 &&
		    w[4] > 0 && fabs(w[3]) > w[4] && fabs(w[5]) > 4) {
			banks++;
			if (i && i+1 < len && tilt <= up(torso+56*(i-1)) && tilt < up(torso+56*(i+1)) &&
			    (peak_bank < 0 || tilt < up(torso+56*peak_bank))) peak_bank=i;
		}
		// Restore damping in a high turn. Sprint mode can trigger midair.
		if (tilt < -.35 && chest > .8 && h > .51 && fabs(w[5]) > 4 && fabs(w[3]) + fabs(w[5]) > 6)
			mem[5]=count + i+16;

		if (seek && i && i < len-2) {
			f64 pitch=w[4];
			if (!front && h > .16 && q[i*Q+2] > .68 && pitch < -5.3) cue=-count-5;
			if (h > .42 && tilt < minimum && (front ? pitch > 7 : pitch < -8)) {
				inversion=i;
				minimum=tilt;
			}
		}
		// Require an upright peak with both feet high.
		if (i >= 14 && i+1 < len && (!mem[7] || mem[7] < count-18) && tilt > .66 && chest > 1.10 &&
		    chest >= a[23-42] && chest > a[23+42] && h > chest - .74 && speed < 2.85) {
			mem[7]=count + i;
			// Leave room for a late push only if the torso can keep up on ascent.
			// Allow .20 m above the .80 m upright stance, fading over one tick of rise.
			f64 high=fmax(a[23-13*42], fmax(a[23-12*42], a[23-11*42]));
			f64 room=unit((.80 + .20 - high)/(.26*9.81*DT));
			mem[8]=2*room*room*(3 - 2*room);
			mem[9]=chest;
			mem[10]=h;
			mem[12]=0;
			mem[6]=atan2(q[6], q[3]);
		}
		if (tilt < -.5 && fmin(a[32], a[41]) < .105 && fmax(a[11], a[20]) > .98) mem[19]=count+24;
	}
	int wheel=mem[19] > count;
	// Leave crouch on sustained roll without pitch launch.
	if (peak_bank > 0 && banks >= 2 && !inversion && !wheel) {
		mem[31]=count+12;
		cue=front=mem[1]=mem[2]=mem[3]=mem[21]=0;
	}
	// Time launch by rise and tilt near peak inversion.
	if (inversion > 4 && inversion < len-3) {
		int delay=-4;
		if (front)
			delay=minimum > -.69 ? 3 : minimum > -.85 ? 1 : -1;
		else if (inversion > 19) {
			Input chest=p+42*inversion + 23;
			delay=chest[-16*42] < .69 ? -2
			      : chest[-19*42] > .886 ? -6
			      : up(torso+56*(inversion+2)) - minimum > .275 ? -5 : -4;
		}
		cue=count + inversion + delay;
		// Keep moving only if pitch dominates through inversion.
		if (front && mem[32]) {
			int streak=0;
			FOR(i,len) {
				Input a=p+42*i, w=v+V*i;
				streak=up(torso+56*i)<-.42 && fmin(a[11],a[20])>.42 && w[4]>7 &&
					w[4]*w[4]>4*(w[3]*w[3]+w[5]*w[5]) ? streak+1 : 0;
				if (streak>=2) break;
			}
			mem[32]=streak>=2;
		}
	}
	// Short preview, load when arms swing back over planted feet.
	if (len == 11 && len == initial_len && cue <= 0) {
		Input a=q+10*Q, w=v+10*V;
		f64 h=fmax(p[11], p[20]), hip=fmax(q[7], q[13]);
		if (count < 38 && fmax(q[22], q[29]) < -.9 && fmin(w[21], w[28]) > 5.5 && hip < -.05 && a[2] > .67 &&
		    fmax(p[431], p[440]) < .1 && h < .1)
			cue=-count-38;
		if (cue < 0 && h < .15 && w[21] + w[28] < -4 && q[22] + q[29] > .6 && hip < -.85)
			cue=count + (a[22] + a[29] < 2.2 ? 37 : 33);
	}
	if (inversion || (cue < 0 && !mem[1])) mem[1]=half_yaw(m, d);
	mem[0]=cue;
	if (!front || !cue || wheel) mem[32]=mem[33]=0;
	int event=cue < 0 ? -50 : cue ? count - cue : -1000;
	int handover=front ? 13 : 6;
	int shift=(lag+2)/4, phase=event + shift;
	if (phase >= -31 && event < handover) {
		// Launches share timing and symmetric channels.
		static const int times[]={-31,-26,-22,-19,-16,-13,-10,-6,-2,2,6,10,14,17};
		int i=0;
		while (i < (front ? 12 : 10) && phase > times[i+1])
			i++;
		f64 z=unit((phase - times[i])/(f64)(times[i+1] - times[i])), command[10];
		Input knot=angles+10*(i+12*front);
		FOR(j,10) command[j]=blend(knot[j], knot[j+10], z);
		if (phase >= -9 && phase <= 7) {
			// Adjust tuck depth for the measured launch momentum.
			momentum(m, d);
			f64 spin=cos(2*mem[1])*d->subtree_angmom[4] - sin(2*mem[1])*d->subtree_angmom[3];
			f64 tuck=front ? clip(.23*(28.15 - spin), .69) : clip(.18*(33 + spin), .25);
			command[0]=fmax(-2.679, command[0] - tuck);
			command[8]=fmax(-1.83, command[8] - tuck);
		}
		symmetric(out, command);
		// Estimate launch torque deficit at arrival.
		if (weak && phase < -7)
			FOR(j,U)
				out[j] +=
				    weak *
				    clip(out[j] - d->qpos[j+7] + (VBIAS(j)/KP(j) - .005*(lag + age))*d->qvel[j+6], .9);
		return -1;
	}
	int hold=event >= handover && event < 32 && p[23] > .64 && up(torso) >= .46;
	int settle=hold || (event >= -52 && event < handover);
	// Sprint mode: reject infeasible acceleration, lower overflying feet
	Vector vel[51];
	Positions body[51];
	// Fast gains on approach and in flight, 400 ms decay.
	f64 *mode=mem+18;
	f64 fast=fmax((peak - 1.65)/0.85, (height - 0.185)/.14);
	*mode=wheel || settle ? 0 : unit(fmax(fast, *mode - .05));
	f64 low=unit((.565 - q[2])/.16);
	*mode*=1. - low;
	int guard=!wheel && event < -52;
	f64 standing=guard*(1 - low);
	f64 air=standing*unit((height - .15)/.10);
	f64 K[41], calm=unit((1.28 - peak)/.6);
	FOR(j,41) {
		f64 a=reference_gain[j]*(j < 38 ? 1 : calm);
		K[j]=blend(a, fast_gain[j], *mode)*(j < 38 ? 1 : 1 - low);
	}
	K[39]+=.036 + .075 * *mode;
	// Delayed stand corrections in units of 1/160.
	const f64 delayed=standing*unit((age + lag-2)*.24);
	static const signed char correction[41]={
		-28,-41,74,-30,71,34,-5,20,
		-5,-27,-51,
		25,-54,37,-32,-18,-2,-51,-28,
		5,0,-4,-13,0,2,0,
		-8,-9,9,11,0,
		0,-8,30,0,0,0,
		50,0,90,100
	};
	FOR(k,41) K[k]*=1 + delayed*(correction[k]/160.);

	f64 run=unit((horizontal - K[35])/K[36]);
	if (settle || wheel || peak < 1.50) run=0;
	if (!count) {
		mem[23]=horizontal > 1.4 && slide > .65*span;
		if (guard && q[2] > .5) {
			mem[24]=hypot(v[0], v[1]) < .22 && peak < .3;
			if (len > 1) mem[4]=unit((hypot(v[0] - travel[0], v[1] - travel[1]) - .25)*5);
		}
	}
	mem[22]=guard ? unit(fmax(mem[22] - .02, (slide/span - .35)/.34)) : 0;
	if (mem[23]) mem[22]*=unit((count-28)/32.);
	f64 brake=mem[22]*(1 - low)*(.5 + .5*unit((.74 - mu)*4));
	// Start low on both feet when nearly still.
	if (mem[24] && guard) brake=fmax(brake, unit((28 - count)/12.));
	// Bound impulse to about half a stance.
	f64 slip=standing*unit((.54 - mu)*5)*unit((count-10)*.1);
	int left=mem[7] - count;
	int leap=guard && mem[7] && left <= 39 && left >= -24 && p[23] > .65 && len > 1;
	f64 until_peak=DT*(left + mem[8]);
	// Once both feet have lifted, predict lower ankle height at ballistic apex.
	if (leap && until_peak <= .26 && left > 0) {
		momentum(m, d);
		f64 lo=fmin(d->xpos[23], d->xpos[44]), speed=fmax(0, d->subtree_linvel[5]);
		f64 ankle=lo + speed*speed/19.62;
		// Retract only if the reference also shortens its torso-to-foot span.
		f64 shape=unit((.68 - (mem[9] - mem[10]))/.16);
		f64 bend=.26*shape*unit((lo - .11)/.07)*unit((mem[10] - ankle)/.30);
		if (speed > .5) mem[12]+=fmin(.06, fmax(0, bend - mem[12]));
	}
	// Upright crest with both soles high before edits.
	int crest=0;
	f64 aim=0, load[V]={0}, gain=0, stroke=0;
	if (guard && height > .22)
		RANGE(j,shift+4, mju_min(len-1, shift+22)) {
			Input a=p+j*42;
			if (a[23] > .93 && a[23] >= a[23-42] && a[23] > a[23+42] && fmin(a[11], a[20]) > .22 &&
			    up(torso + j*56) > .65) {
				crest=j - shift;
				// Allow torso to COM offset and tracking error.
				aim=fmin(1.02, a[23] - .14);
				break;
			}
		}
	int visible=len;
	Ref view[H+1];

	// Bound support drift and regularize stance.
	if (!settle) {
		f64 load=leap ? 1 : brake, weight=fmax(slip, fmax(run, load));
		int z=len-1;
		f64 pace=leap ? 0 : unit((horizontal - .45)*1.8)*unit((count-26)*.06);
		// Use COM velocity on loading, pelvis otherwise.
		int push=z && weight > .001 && !leap;
		if (push) momentum(m, d);
		Input current=push ? d->subtree_linvel+3 : d->qvel;
		f64 pull[2];
		// Project heading two stances. Ignore reversals near rest.
		int second=mju_min(2*end, z);
		f64 omega=0, forward=0;
		if (second > end+4) {
			f64 h=DT*(second - end), x=(q[second*Q] - q[end*Q])/h,
			       y=(q[second*Q+1] - q[end*Q+1])/h;
			f64 norm=(horizontal + .05)*(hypot(x, y) + .05);
			omega=(travel[0]*y - travel[1]*x)/(.5*(duration + h)*norm);
			forward=(travel[0]*x + travel[1]*y)/norm;
		}
		f64 capacity=.64*mu*9.81;
		f64 turn=horizontal*fabs(omega);
		f64 margin=unit((capacity - turn)/capacity)*unit(2*forward);
		K[31]+=.17*run*pace*margin;
		FOR(k,2)
			pull[k]=blend(K[31]*travel[k], pace*clip(.84*travel[k], 1.35), brake) +
				  .32*clip(1.4*(q[k] - d->qpos[k]), 1) - current[k];
		f64 demand=mju_norm(pull, 2), budget=.13*9.81*mu;
		slip*=unit((demand - .4*budget)*4);
		weight=fmax(slip, fmax(run, load));
		int edit=z && weight > .001;
		f64 fraction=budget/fmax(budget, demand);
		FOR(k,2)
			travel[k]=leap ? clip(.72*current[k], 1.2)
					 : current[k] + blend(clip(pull[k], K[32]), fraction*pull[k], slip);
		if (initial_len <= 11 && z && guard) len=mju_max(30, len);
		FOR(i,len) {
			int j=mju_min(i, z);
			f64 *x=target[i];
			mju_copy(x, q+j*Q, Q);
			mju_copy(*rot[i], r+56*j, 56);
			mju_copy(*body[i], p+42*j, 42);
			if (i > z) {
				// Extrapolate by up to 65 ms.
				f64 f=1 - exp((z-i)*DT/.075);
				mj_integratePos(m, x, v+z*V, .0654*f);
				mju_addToScl(*body[i], l+z*42, .0654*f, 42);
				FOR(k,2) x[k]=blend(q[k], q[z*Q+k], (f64)i/z);
				mju_copy3(body[i][0], x);
				FOR(b,2) {
					f64 *foot=body[i][3+3*b];
					f64 h=p[z*42+11+b*9];
					foot[2]=blend(h, .073, f);
					// Swing travels with the pelvis.
					f64 free=unit((h - .076)/.083);
					FOR(k,2)
						foot[k]+=free*((x[k] - q[z*Q+k]) - .0654*f*v[z*V+k]);
				}
			}
			bound(m, x, NULL);
			if (!edit) continue;
			f64 reach=.627, knee=.67, toe=0, lift=0, load_leg=.7*brake;
			if (leap) {
				// Move the whole jump together.
				f64 t=DT*fabs(i - left - mem[8]), u=t - .26, h=unit(1 - u/.125), rise=unit((u - .125)/.19);
				reach=.515 + .155*h*h + .12*rise;
				lift=4.905*fmax(0, .26*.26 - t*t) + .05*h;
				knee=1.62 - 1.26*h - .9*rise + .35*unit(-u/.105);
				toe=.51*unit(1 - fabs(u)/.092);
				f64 s=unit((.20 - DT*abs(i-left))/.18), bend=mem[12]*s*s*(3 - 2*s);
				knee+=bend;
				reach-=.11*bend;
				lift+=.11*bend;
				load_leg=1;
				mju_zero(x+3, 19);
				x[3]=cos(mem[6]);
				x[6]=sin(mem[6]);
				x[22]=x[29]=.65 - 1.95*unit((.42 - t)/.178) + 1.35*unit((.215 - t)/.17);
			}
			// Symmetric loading stance.
			f64 R[9], leg[6]={-.47*knee, 0, 0, knee, fmax(-.77, toe - .53*knee)};
			FOR(k,12) x[7+k]+=load_leg*(leg[k%6] - x[7+k]);
			f64 rise=reach + lift - x[2];
			x[2]+=load_leg*(leap ? rise : clip(rise, .08));
			FOR(k,2) {
				f64 delta=weight*((leap ? d->qpos : q)[k] + DT*i*travel[k] - x[k]);
				x[k]+=delta;
				FOR(b,14) body[i][b][k]+=delta;
				x[k+4]*=1 - .48*brake;
			}
			mju_normalize4(x+3);
			mju_quat2Mat(R, x+3);
			f64 split[3];
			mju_sub3(split, body[i][3], body[i][6]);
			FOR(b,2) {
				int id=3+3*b, side=1-2*b;
				f64 *foot=body[i][id];
				FOR(k,2) {
					f64 width=(leap ? .128 : .12)*R[3*k+1];
					width+=clip(.29*pace*(split[k] - 2*width), .18);
					foot[k]+=load*(x[k] + side*width - leap*.022*R[3*k] - foot[k]);
				}
				foot[2]-=run*K[33];
				foot[2]+=load*(.073 + lift + .09*pace*unit(4*side*split[2]) - foot[2]);
				if (leap) mju_copy4(rot[i][id], x+3);
			}
			mju_copy3(body[i][0], x);
		}
		// Blend measured stance into reference about the drift origin.
		int remaining=mem[31] - count;
		if (remaining > 0 && guard && !leap && z) {
			edit=1;
			K[39]+=.26*remaining/12;
			mj_kinematics(m, d);
			FOR(i,mju_min(remaining, len)) {
				f64 t=(remaining - i)/12., w=t*t*(3-2*t), delta[V];
				f64 *x=target[i];
				mj_differentiatePos(m, delta, 1, x, d->qpos);
				delta[0]=delta[1]=0;
				mj_integratePos(m, x, delta, w);
				bound(m, x, NULL);
				mju_copy3(body[i][0], x);
				mju_copy4(rot[i][0], x+3);
				FOR(b,2) {
					int j=3+3*b, id=7+7*b;
					FOR(k,3) {
						f64 y=d->xpos[3*id+k] + (k < 2 ? q[k] - d->qpos[k] : 0);
						body[i][j][k]=blend(body[i][j][k], y, w);
					}
					mju_subQuat(delta, d->xquat+4*id, rot[i][j]);
					mju_quatIntegrate(rot[i][j], delta, w);
				}
			}
		}
		// Release both feet in upright flight.
		if (guard && !leap && z && len == z+1 && height > .29)
			FOR(i,len) {
				Input a=p+42*i;
				f64 lift=unit((fmin(a[11], a[20]) - .19)/.23);
				lift*=unit((up(torso+56*i) - .62)/.22);
				if (lift <= 0) continue;
				FOR(b,2) {
					f64 *foot=body[i][3+3*b];
					foot[2]+=lift*fmin(.09, fmax(0, a[11+b*9] - foot[2]));
				}
			}
		if (edit || len > z+1)
			FOR(i,len) {
				// Skip unused velocities.
				if (i > H + shift && i+1 < len) continue;
				int lo=i ? i-1 : 0, hi=mju_min(i+1, len-1);
				mj_differentiatePos(m, vel[i], DT*(hi - lo), target[lo], target[hi]);
				if (i > z)
					bound(m, target[i], vel[i]);
				else if (leap) {
					mju_copy(vel[i] + 22, v+i*V + 22, 15);
					vel[i][28]=vel[i][21];
				}
			}
		else
			mju_copy(*vel, v, V*len);
	}
	int ok=replay(m, d, sent, count, age + lag, stop_at);
	if (ok < 0) goto late;
	if (!ok) return -89;

	f64 drift[2]={0}, response[2]={0};
	_Static_assert((H + 2) * sizeof(Node) <= (700u << 10), "preview storage");
	Support support_at[51];
	if (settle) {
		// Stationary target on the feet.
		mj_kinematics(m, d);
		static const f64 stance[][13]={
		    {.566903,.94144517,.33716611,-1.48,1.11,-.31781,.16,.92,-.27,.185},
		    {.55115,.99362269,.11275618,-1.04,1.23,-.416,.06,-1.09,-.27,.185}};
		Input a=stance[hold || front];
		f64 *pose=target[0], save[Q], center[2];
		mju_copy(save, d->qpos, Q);
		FOR(k,2) center[k]=.5*(d->xpos[21+k] + d->xpos[42+k]);
		pose[0]=pose[1]=0;
		pose[2]=a[0];
		mju_mulQuat(pose+3, (f64[]){cos(mem[1]), 0, 0, sin(mem[1])}, (f64[]){a[1], 0, a[2], 0});
		symmetric(pose+7, a+3);
		if (hold) pose[22]=pose[29]=pose[25]=pose[32]=-.64;
		mju_copy(d->qpos, pose, Q);
		mj_kinematics(m, d);
		FOR(k,2) pose[k]=center[k] - .5*(d->xpos[21+k] + d->xpos[42+k]);
		FOR(b,2) {
			int f=3+3*b, id=7+7*b;
			mju_copy3(body[0][f], d->xpos+3*id);
			mju_addTo(body[0][f], pose, 2);
			mju_copy4(rot[0][f], d->xquat+4*id);
		}
		mju_copy(d->qpos, save, Q);
		len=1;
		mju_zero(vel[0], V);
		if (mem[32] && phase < -31 && visible>=17) {
			f64 axis[]={cos(2*mem[1]),sin(2*mem[1])};
			// Sign records which leg swings first. Remember the start and contact line.
			if (!mem[33]) {
				int side=p[42*8+11]>p[42*8+20]?1:-1;
				mem[33]=side*(count+1);
				mju_copy(mem+34,center,2);
				mem[36]=clip(mju_dot(axis,q+Q*16,2)-mju_dot(axis,q,2),.19);
				mem[36]=fmax(0,mem[36])*unit((mu-.22)*3);
			}
			int t=count+1-fabs(mem[33]);
			if (t<27 && mem[36]>0) {
				// The trailing foot passes the lead foot. The lead foot closes.
				f64 first=.75*mem[36], line=1.35*mem[36];
				f64 start=mju_dot(axis,mem+34,2)-mju_dot(axis,center,2);
				start=clip(start,.28);
				len=14;
				for (int i=len-1;i>=0;i--) {
					f64 *x=target[i], f=unit((t+i-1)/26.);
					f64 advance=line*f*f*(3-2*f), sway=0;
					if (i) mju_copy(x,pose,Q);
					FOR(b,2) {
						int id=3+3*b, last=b!=(mem[33]<0);
						int n=t+i;
						f64 a=unit((n-1)/8.), b2=unit((n-10)/9.), c=unit((n-20)/7.);
						f64 s=last ? b2 : n<10 ? a : c;
						f64 dx=last ? line*fade(b2) : first*fade(a)+(line-first)*fade(c);
						f64 arch=16*s*s*(1-s)*(1-s), *leg=x+7+6*b;
						sway+=.024*(2*b-1)*arch;
						f64 *foot=body[i][id];
						if (i) mju_copy3(foot,body[0][id]);
						if (i) mju_copy4(rot[i][id],rot[0][id]);
						mju_addToScl(foot,axis,start+dx,2);
						foot[2]+=.036*arch;
						leg[0]-=.125*arch;
						leg[3]+=.25*arch;
						leg[4]-=.125*arch;
					}
					mju_addToScl(x,axis,start+advance,2);
					x[0]-=axis[1]*sway;
					x[1]+=axis[0]*sway;
				}
				FOR(i,len-1)
					mj_differentiatePos(m,vel[i],DT,target[i],target[i+1]);
				if (t+len-1>=27) memset(vel[len-1],0,V*sizeof(f64));
				else mju_copy(vel[len-1],vel[len-2],V);
			}
		}
	} else
		support(body, rot, vel, air, support_at, len);
	// Avoid changing the contact derivative near a get-up.
	f64 prone=fade((.40 - tallest)*10);
	// Build goals on demand.
	f64 danger=0;
	// Allow slight slip.
	f64 grip=blend(K[27], mu, K[38]);
	if (guard && low < .10) grip=fmin(grip, 1.075*mu);
	int sub=4, horizon;

	int warm=count && (event < handover || event > handover+1) ? mem[2] - 1 : 0;
	f64 dt=m->opt.timestep, relax=0;
	// Full horizon unless divergent.
	horizon=wheel ? 20 : front ? 10 : 16;
	f32 center[H+1][2][B+1];
	f32 sag[H+1][B+1];
	f32 tilt[H+1][3][B+1];
	if (guard && low_support(body[0], rot[0]) > .12) horizon=19;
	// Include landing.
	int high=guard && low < .1 && (leap || height > .21);
	if (high) horizon=20;

	FOR(i,horizon+1) {
		Node *n=plan + i;
		int step=i + shift, t=mju_min(step, len-1);
		Ref goal={.q=target[t], .v=vel[t], .p=body[t], .r=rot[t], .guard=guard, .wheel=wheel, .turn=wheel && !settle};
		// Transfer from hands to feet.
		int ankle=wheel && !settle && goal.p[3][2] < goal.p[6][2] ? 3 : 6;
		int down=wheel && !settle && body[t+1 < len ? t+1 : t][ankle][2] < body[t ? t-1 : 0][ankle][2];
		if (settle)
			goal.locked[0]=goal.locked[1]=.5;
		else if (wheel && !down && goal.p[7][2] < .78) {
			goal.low=.5;
			mju_copy(goal.drift, drift, 2);
		} else {
			f64 floor=goal.low=low_support(goal.p, goal.r);
			if (floor < 1 && t < len-1) {
				Support a=support_at[t];
				goal.gamma=a.gamma;
				goal.gain=K[14]*(1 - floor)*(1 - K[34]*run);
				FOR(k,2) {
					goal.icp[k]=a.point[k];
					f64 plant=unit((.20 - goal.p[3+3*k][2])*9);
					goal.locked[k]=blend(a.locked[k], plant, .32*run);
				}
			}
			FOR(k,2) {
				goal.drift[k]=drift[k] - response[k]*floor;
				// Retain the last support.
				if (step >= len) {
					goal.drift[k]+=.5*DT*(step - t)*(vel[t][k] + vel[len/2][k]);
					if (t) goal.locked[k]=.65*support_at[t-1].weight[k];
				}
			}
			if (down) {
				// Resume foot capture.
				f64 wrist=fmin(goal.p[10][2], goal.p[13][2]);
				f64 hand=unit(.6 + 3*(goal.p[ankle][2] - wrist));
				goal.low=blend(goal.low, .5, hand);
				goal.gain*=1 - hand;
				FOR(k,2) {
					goal.drift[k]=blend(goal.drift[k], drift[k], hand);
					goal.locked[k]*=1 - hand;
				}
			}
		}
		if (!i) {
			// Coarser slow support.
			sub=goal.low > .35 ? 2 : 4;
			relax=.68 + .18*goal.low;
			m->opt.timestep=DT/sub;
		}
		goal.prev=i ? n[-1].u : count ? sent+31*(count-1) : NULL;
		Node *prev=i < warm ? n+1 : NULL;
		row x={0};
		if (prev) error(m, x, prev->q, prev->v, d->qpos, d->qvel);
		mju_copy(n->q, d->qpos, Q);
		mju_copy(n->v, d->qvel, V);
		// Arrival uncertainty in 20 ms stages. Use the measured delay,
		// including the sensor age. The saved terminal velocity is valid.
		int rate=prev && guard && !leap && !settle && goal.low<.1 && i<6;
		f32 sigma=.125f + .035f*(lag + age), dv[12]={0};
		if (rate)
			FOR(k,12) dv[k]=prev[1].v[k+6]-prev->v[k+6];
		FOR(j,U) {
			f64 u0=goal.q[7+j] - VBIAS(j)/KP(j)*goal.v[6+j];
			n->desired[j]=u0;
			if (!prev) n->u[j]=u0;
			if (prev) {
				f32 z=relax*prev->F[j][B];
				FOR(k,B) z+=x[k]*prev->F[j][k];
				// One late command shifts all twelve joint rates together.
				if (rate && j<12) {
					f32 offset=0, sensitivity=0, noise=0;
					FOR(k,12) {
						f32 f=prev->F[j][V+k+6];
						offset+=f*x[V+k+6];
						sensitivity+=f*dv[k];
						noise+=.49f*f*f;
					}
					noise+=(sigma*sensitivity)*(sigma*sensitivity);
					z-=offset*noise/(noise+offset*offset+1e-9f);
				}
				f64 max=j < 12 ? K[25] : j == 12 ? .9 : j < 15 ? .24 : wheel ? 1.71 : .72;
				n->u[j]=u0 + clip(prev->u[j] - u0 + clip(z, K[24]), max);
			}
		}
		if (cpu() > stop_at) goto late;
		int exact=!i || (i == 1 && (wheel || settle));
		// Anticipate impact.
		if (i == 1 && high) {
			FOR(b,2) {
				f64 twist[6];
				int id=7 + b*7;
				mj_objectVelocity(m, d, mjOBJ_BODY, id, twist, 0);
				f64 v=twist[5] - .08*hypot(twist[0], twist[1]);
				if (v < -.45 && d->xpos[3*id+2] + .026*v < .115) exact=1;
			}
			if (d->ncon && d->qfrc_constraint[2] > 700.) exact=1;
		}
		if (i < horizon && !advance(m, d, n, K, exact, wheel, grip, i%5 == 0, guard*goal.low, prone)) {
			if (!i || exact) goto failed;
			horizon=i;
		}
		if (i == horizon) {
			geometry(m, d);
			mj_jacSubtreeCom(m, d, *n->J, 1);
			mj_angmomMat(m, d, *n->L, 1);
		}
		if (crest && !i && exact) {
			stroke=fmax(.055, .75 - d->subtree_com[5]);
			support_load(m, d, load, sub);
		}
		// Check takeoff extension.
		if (stroke && i == 1 && load[2] > 135.) {
			f64 jac[3][V];
			mj_jacSubtreeCom(m, d, *jac, 1);
			f64 speed=mju_dot(jac[2], n->v, V), gravity=9.81;
			f64 missing=fmax(0, aim - d->subtree_com[5]);
			// Release at full extension.
			f64 target=sqrt(2*gravity*fmax(0, missing - stroke));
			f64 until=DT*(crest-1) - target/gravity;
			f64 acceleration=(target - speed)/fmax(.065, until);
			f64 additional=(gravity + acceleration)*m->body_subtreemass[1] - load[2];
			gain=unit(.4*additional/load[2])*.38*unit((target - .3)*2);
		}
		// Reuse the first momentum map at arrival.
		if (!i && !settle)
			FOR(k,2) {
				f64 dx=n->q[k] - goal.q[k], speed=0;
				FOR_DOF(j)
					speed+=(n->J[k][j] + (1-2*k)*n->L[1-k][j]/K[16])*(n->v[j] - goal.v[j]);
				f64 reach=clip(dx, K[17]), kick=K[18]*speed - reach;
				response[k]=kick + clip(dx, guard ? .22 : .15);
				drift[k]=dx + kick + .72*slip*reach +
					   mem[4]*unit((24 - count)/12.)*(reach + clip(.18*speed, .18));
			}
		if (i) {
			// Reuse ankle and COM positions from stage errors.
			// One map per tracked body.
			f64 align[4], inv[4];
			if (goal.low) {
				mju_negQuat(inv, goal.r[0]);
				mju_mulQuat(align, d->xquat+4, inv);
			}
			if (wheel && !settle && goal.p[7][2]<.85 && fmin(goal.p[10][2],goal.p[13][2])<.38) {
				f64 J[3][V];
				int k=mju_min(len-1,t+2);
				mj_jacBody(m,d,*J,NULL,18);
				if (lift_row(sag[i],J[2],n->v,d->xpos[56],body[k][7][2],DT*(k-t)))
					goal.lift=sag[i];
			}
			// Gravity in torso frame.
			if (goal.low && guard) {
				f64 orientation[9], J[3][V];
				mju_quat2Mat(orientation, goal.r[7]);
				mj_jacBody(m, d, NULL, *J, 18);
				goal.tilt=tilt[i];
				FOR(k,3) {
					Input a=d->xmat+162 + k;
					FOR(j,21) tilt[i][k][j]=a[3]*J[0][j] - a[0]*J[1][j];
					tilt[i][k][B]=a[6] - orientation[k+6];
				}
			}
			// A common translation of the low body has no local marker penalty.
			// Average the ten Jacobians so a single slipping limb cannot dominate.
			if (goal.low && guard && prone) {
				goal.center=center[i];
				goal.press=prone;
				memset(center[i],0,sizeof(center[i]));
			}
			const int slot[]={3,6,2,5,8,9,10,11,12,13};
			const int index[]={7,14,5,12,20,22,25,27,29,32};
			FOR(b,goal.low ? 10 : 2) {
				int id=index[b], a=slot[b];
				Input point=d->xpos+3*id;
				f64 j[6][V], e[6], ang[3];
				mj_jacBody(m, d, *j, b < 2 ? j[3] : NULL, id);
				if (goal.center) FOR(k,2) {
					f32 *a=goal.center[k];
					FOR_DOF(axis) a[axis]+=.1*j[k][axis];
					a[B]+=.1*(point[k]-goal.p[slot[b]][k]-goal.drift[k]);
				}
				if (b < 2) {
					mju_sub3(e, point, goal.p[a]);
					mju_subFrom(e, goal.drift, 2);
					mju_subQuat(ang, d->xquat+4*id, goal.r[a]);
					mju_mulMatVec3(e+3, d->xmat+9*id, ang);
					FOR(k,6) {
						FOR(axis,18) n->feet[b][k][axis]=j[k][axis];
						n->feet[b][k][B]=e[k];
					}
				}
				if (goal.low) {
					mju_sub3(ang, goal.p[a], goal.p[0]);
					mju_rotVecQuat(e, ang, align);
					FOR(k,3) {
						f32 *marker=n->marker[b][k];
						RANGE(axis,6,V) marker[axis]=j[k][axis];
						marker[B]=point[k] - d->xpos[3+k] - e[k];
					}
				}
			}
		}
		mju_subFrom(goal.icp, d->subtree_com+3, 2);
		// Reduce trust after tilt or sag.
		if (i == 5 && guard && view[0].low < .15) {
			f64 tilt=fabs(d->xmat[170] - up(goal.r[7])), drop=goal.p[7][2] - d->xpos[56];
			danger=unit((fmax(3.2*tilt, 10*drop) - .34)*2.6)*unit((mem[25] - .075)*16);
		}
		view[i]=goal;
		if (exact)
			FOR(k,sub-1) {
				if (cpu() > stop_at) goto late;
				if (!tick(m, d)) goto failed;
				if (stroke && !i) support_load(m, d, load, sub);
			}
	}
	K[24]*=1 - .58*danger;
	K[39]+=.4*danger;
	mem[2]=horizon;

	_Alignas(64) row P[N];
	for (int i=horizon; i >= 0; i--) {
		if (cpu() > stop_at) goto late;
		int sample=(i+2)/5*5;
		if (sample > horizon || i == horizon) sample=horizon;
		if (!backward(m, plan + i, plan + sample, view[i], P, i == horizon, i, K)) goto failed;
	}
	m->opt.timestep=dt;
	FOR(j,U) {
		f64 u=plan->u[j] + clip(relax*plan->F[j][B], K[24]);
		if (count) {
			f64 old=view[0].prev[j];
			// Center the target on broad support.
			f64 delta=clip(old - u, .5);
			f64 next=plan[1].u[j] + (horizon > 1 ? clip(relax*plan[1].F[j][B], K[24]) : 0);
			f64 rho=(j < 12 ? K[22] : K[23]) + .10*view[0].low + .25*brake;
			if (mem[5] <= count && guard && view[0].low < .15) rho*=1 - *mode;
			f64 w=guard ? unit((view[0].low - .1)*1.25) : 0;
			u+=rho*delta + w*((.29 - rho)*delta + .31*clip(next - u, .5));
			if (event >= handover && event <= 44) u+=.54*clip(old - u, CAP(j)/KP(j));
		}
		// Anticipate stops.
		f64 v0=plan->v[j+6], v1=plan[1].v[j+6], speed=.7*v0 + .3*v1;
		f64 z=blend(plan->q[j+7] + .023*v0, plan[1].q[j+7] + .012*v1, .36);
		u-=clip(5*stop(m, j, z, .5, .019), .37);
		u-=.04*clip(excess(speed, j, .85), 5);
		// Keep landing travel.
		if (!front && event >= 10 && event <= 12 && (j == 4 || j == 10)) u=fmin(.4, u + .52);
		// Estimate peak knee extension after the foot unloads.
		if (count && guard && peak>1.5 && view[0].low<.1 && !leap && (j==3 || j==9)) {
			f64 v=plan->v[6+j], now=plan->q[7+j];
			f64 bound=now-fmin((8+.026*v)/20.64,(8+.359*v)/14.252);
			bound=fmax(bound,now-(8-.09*v)/18.18);
			f64 free=unit((view[0].p[3+3*(j/6)][2]-.078)*20);
			u+=free*clip(fmax(0,bound-u),.3);
		}
		out[j]=u;
	}
	// Reinforce leg extension.
	if (gain > 0)
		FOR(b,2)
			RANGE(j,6*b + 3, 6*b + 5)
				extend(m, plan, out + j, j, -gain*load[6+j]);
	f64 delta[U];
	mju_sub(delta, out, plan->u, U);
	mem[25]=guard ? .68*mem[25] + .32*mju_norm(delta, U)/sqrt(U) : 0;
	return -1;
late:
	m->opt.timestep=.005;
	invalidate(plan);
	return -90;
failed:
	m->opt.timestep=dt;
	return -89;
}

// Integer IEEE-754 magnitude rejects NaNs and infinities under fast-math.
static int within(const f64 *x, int n, f64 limit) {
	uint64_t bound, bits;
	memcpy(&bound, &limit, sizeof bound);
	for (int i=0; i < n; i++) {
		memcpy(&bits, x+i, sizeof bits);
		if ((bits << 1) > (bound << 1)) return 0;
	}
	return 1;
}

int transfer(mjModel *m, mjData *d, const mjModel *calibration, const mjData *s) {
	for (int i=0; i < mjNWARNING; i++)
		if (s->warning[i].number) return 0;
	if (!within(s->qpos, 7,1e5) || !within(s->qpos+7,31,10) || !within(s->qvel, 37,1000) ||
	    !within(s->ctrl, 31, 100))
		return 0;

	memcpy(d->qpos, s->qpos, 38*sizeof(f64));
	memcpy(d->qvel, s->qvel, 37*sizeof(f64));
	memcpy(d->ctrl, s->ctrl, 31*sizeof(f64));
	memset(d->qacc_warmstart, 0, 37*sizeof(f64));
	memcpy(m->body_ipos, calibration->body_ipos, 3*m->nbody*sizeof(f64));
	memcpy(m->geom_friction, calibration->geom_friction, 3*m->ngeom*sizeof(f64));
	return 1;
}

typedef int (*Estimate)(mjModel *,mjData *,void *,void *,f64 *,int,int,int,f64);

// Controller owns all pointers for one episode.
int drive(Estimate estimate, void **fixed, void *filter, void *rows, void **ref,
	  f64 *sent, int tick, int count, int n, int len, int palms_start, int initial, f64 stop_at) {
	mjModel *observer=fixed[0], *m=fixed[3];
	mjData *state=fixed[1], *d=fixed[4];
	Node *plan=fixed[5];
	f64 *out=fixed[6];
	int lag=estimate(observer,state,filter,rows,sent,tick,count,n,stop_at);
	if (lag!=-90 && (lag<0 || lag>122 || lag%16>10)) return -92;
	if (!transfer(m,d,palms_start?fixed[2]:observer,state)) return -92;
	if (fabs(mju_dot(state->qpos+3,state->qpos+3,4)-1)>.002) return -92;
	if (lag==-90) invalidate(plan);
	else {
		int z=run(m,d,plan,out,fixed[7],sent,ref[0],ref[1],ref[2],ref[3],ref[4],
			  lag,n,len,palms_start,initial,stop_at);
		FOR(i,mjNWARNING) if (d->warning[i].number) return -89;
		if (z!=-90) return z;
	}
	memcpy(out,n?sent+31*(n-1):state->qpos+7,U*sizeof(f64));
	out[29]=out[30]=0;
	if (!within(out,U,100)) return -92;
	return lag==-90?-91:-90;
}
