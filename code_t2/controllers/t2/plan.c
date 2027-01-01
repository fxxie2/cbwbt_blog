#include <math.h>
#include <stdlib.h>
#include <mujoco/mujoco.h>
#include <string.h>
#include <time.h>
#include <stdint.h>


// T2 walking and running gains fitted in simulation.
// 0..7 pose/rate, 8..10 feet, 11..18 balance/drift, 19..25 input,
// 26..30 contact, 31..36 running, 37..40 shear/friction/slew/saturation.
static const double race[] = {
	47.836, 2391.5, 172.6, 20.361, 146.04, 45.33, .0085857, .010517, 340.52, 525.99,
	2.6574, 7409.5, 420.71, .97247, 1.2838, .31197, 15.0, 0.1214, .1045, 9.8865,
	.079056, 1.4786, .1799, .15183, .33399, 1.38, 513.28, .44948, 300.0, 35.805,
	.00039096, .58357, .72696, .087516, .77928, 1.0036, .95996, .5491, .49042, .10529,
	.12595
};
static const double walk[] = {
	73.81, 2287.9, 141.46, 18.993, 198.63, 57.198, .004781, .0051869, 551.16, 331.03,
	2.9234, 11993.0, 848.75, 1.1, 1.0883, .31342, 15.501, .078407, .09411, 5.2144,
	.1078, 1.4069, .17516, .14583, .47069, 1.38, 830.79, .58339, 364.14, 35.712,
	.001268, .8, .55, .05, .75, 1.2, .85, .46, .28, .045,
	.2
};
double cpu(void) {
	struct timespec t;
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
	return t.tv_sec + t.tv_nsec * 1e-9;
}

#define RANGE(i, start, stop) for (int i = (start); i < (stop); i++)
#define FOR(i, n) RANGE (i, 0, n)
// Row order is pose, velocity, constant B, actions from X.
#define V 37
#define Q 38
#define U 29
#define X (2 * V + 1)
#define B (X - 1)
#define N 104
#define H 20
#define DT .02
#define MASS (m->body_subtreemass[1])
#define DIAG(i) (m->M_rownnz[i]-1)
// VBIAS includes the actuator sign.
#define KP(j) m->actuator_gainprm[10 * (j)]
#define VBIAS(j) m->actuator_biasprm[10 * (j) + 2]
#define CAP(j) m->actuator_forcerange[2 * (j) + 1]
typedef float row[N];
typedef const double *Input;
typedef double Points[14][3], Quats[14][4], Rates[V];
typedef const mjModel *Plant;
typedef const double (*Drives)[31];
// Legs first in the solver only.
static int motor(int a) { return a < 12 ? a + 19 : a < 15 ? a + 4 : a - 13; }
static int column(int j) { return j >= 19 ? j - 19 : j >= 16 ? j - 4 : j + 13; }
typedef struct {
	int ankle[2];
	double center, half_length, width, depth;
} Sole;
static Sole sole(Plant m) {
	Sole s = {{m->jnt_bodyid[25], m->jnt_bodyid[31]}};
	int id = s.ankle[0], first = m->body_geomadr[id];
	FOR (i, m->body_geomnum[id]) {
		int g = first + i;
		if (!m->geom_priority[g]) continue;
		Input a = m->geom_pos + 3 * g, size = m->geom_size + 3 * g;
		if (size[1] > s.half_length) s.center = a[0], s.half_length = size[1];
		s.width = fmax(s.width, fabs(a[1]));
		s.depth = fmax(s.depth, size[0] - a[2]);
	}
	return s;
}
typedef struct {
	double q[Q], v[V], u[31], desired[U];
	// Feedback replaces the projected dynamics.
	_Alignas(32) row F[V];
	row feet[2][6];
	float marker[10][3][B + 1];
	double J[3][V], L[3][V];
} Node;
typedef struct {
	Input q, v, prev;
	const double (*p)[3], (*r)[4];
	double pelvis[3];
	double brake, gait, low, icp[2], locked[2], drift[2], gamma, gain;
	double limb, tumble, turn, spin, pivot[2], com[3];
} Ref;
typedef struct {
	double weight[2], point[2], locked[2], gamma;
} Support;

static inline double mix(double a, double b, double weight) {
	return a + weight * (b - a);
}
static double sat(double x) {
	return fmin(1, fmax(0, x));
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

// Vertical component of a body's up vector.
static double up(Input q) {
	return 1 - 2 * (q[1] * q[1] + q[2] * q[2]);
}

static void support(const Points * p, const Quats * r, const Rates * vel, double air, Support *s, int len, Sole foot) {
	// Carry support through flight until the foot moves.
	double tau = .26;
	s += len - 1;
	mju_addScl(s->point, p[len - 1][0], vel[len - 1], tau, 2);
	mju_zero(s->locked, 2);
	for (int i = len - 2; i >= 0; i--) {
		s--;
		double point[3] = {0}, step[2], sum = 0;
		FOR (k, 2) {
			int id = 3 + 3 * k;
			Input f = p[i][id], q = r[i][id];
			step[k] = mju_dist3(f, p[i + 1][id]);
			double w = exp(-fmax(f[2] - foot.depth - .017, 0) / .035 - step[k] / .0086);
			sum += s->weight[k] = w;
			double center[3];
			mju_rotVecQuat(center, (double[]){foot.center, 0, 0}, q);
			mju_addTo3(center, f);
			mju_addToScl3(point, center, w);
		}
		double alpha = .074;
		if (air) {
			// Approximate vertical support by ground proximity.
			double g = sat((.15 + foot.depth - fmin(p[i][3][2], p[i][6][2])) / .08);
			double b = 1 / (1 + DT * tau * (9.81 / .67) * g);
			tau = (tau + DT) * b;
			alpha += air * (.926 - b);
		}
		s->gamma = mix(.26, tau, air);
		FOR (k, 2) {
			double x = sum > .08 ? point[k] / sum : p[i][0][k];
			s->weight[k] /= fmax(.08, sum);
			s->point[k] = mix(s[1].point[k], x, alpha);
			s->locked[k] = mix(s[1].locked[k] * exp(-step[k] / .09), s->weight[k], alpha);
		}
	}
}

static double low_support(const Points p) {
	// Reduce upright balance feedback at knee and hand support.
	double z = p[0][2], height = fmin(z, fmin(p[10][2], p[13][2]));
	double hands = fmin((.38 - height) / .12, (.72 - z) / .12);
	double knees = fmin(.82, (.19 - fmin(p[2][2], p[5][2])) / .11);
	return sat(fmax(fmin(hands, 1.65 - z * 1.5), knees));
}

// Use the lower hand capsule tip.
static void palm(Plant m, int k, Input p, Input q, double z[3]) {
	int g = m->body_geomadr[m->jnt_bodyid[9 + 7 * k]];
	double axis[3], a[4];
	mju_mulQuat(a, q, m->geom_quat + 4 * g);
	mju_rotVecQuat(axis, (double[]){0, 0, m->geom_size[3 * g + 1]}, a);
	mju_rotVecQuat(z, m->geom_pos + 3 * g, q);
	mju_addTo3(z, p);
	mju_addToScl3(z, axis, axis[2] > 0 ? -1 : 1);
	z[2] -= m->geom_size[3 * g];
}

// Blend the pivot between feet and palms by clearance.
static void transfer(Plant m, Ref *g, Sole sole) {
	g->turn = sat((.84 - up(g->r[0])) / .86) * sat((fmax(g->p[3][2], g->p[6][2]) - .18) / .52);
	if (!g->turn) return;
	double sum = 0;
	FOR (k, 2) {
		int a = 3 + 3 * k, h = 10 + 3 * k;
		double hand[3], foot[3];
		palm(m, k, g->p[h], g->r[h], hand);
		mju_rotVecQuat(foot, (double[]){sole.center, 0, -sole.depth}, g->r[a]);
		mju_addTo3(foot, g->p[a]);
		FOR (j, 2) {
			Input t = j ? foot : hand;
			double w = exp(-fmax(0, t[2]) / .06);
			sum += w;
			mju_addToScl(g->pivot, t, w, 2);
		}
	}
	mju_scl(g->pivot, g->pivot, 1. / sum, 2);
}

static double lim(double x, double a) {
	return fmax(-a, fmin(x, a));
}
static void add(float *restrict a, float k, const float *restrict b) {
	FOR (i, N)
		a[i] += k * b[i];
}
static void cost(row *P, const float *j, float w, int width) {
	FOR (i, width)
		if (j[i]) {
			float z = w * j[i];
			FOR (k, width)
				P[i][k] += z * j[k];
			P[i][B] += z * j[B];
		}
}
static void marker(float *row, Input j, int start, double e) {
	RANGE (i,start,V) row[i]=j[i];
	row[B]=e;
}
static void error(Plant m, float *x, Input q, Input v, Input q1, Input v1) {
	double t[V];
	mj_differentiatePos(m, t, 1, q, q1);
	FOR (i, V)
		x[i] = t[i], x[V + i] = v1[i] - v[i];
}

// Root-to-pivot path and RHS.
typedef float lanes __attribute__((vector_size(32), aligned(1), may_alias));
typedef double Branch[16];
static int *chain(Plant m, int i) {
	return m->M_colind + m->M_rowadr[i];
}
typedef double block __attribute__((vector_size(32), aligned(1), may_alias));
static inline block cross(block a, block b) {
	return (block){a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0],0};
}

// Momentum correction at the COM of the branch moved by each joint.
// W and C accumulate spin and its increment. P and T gather linear
// momentum and impulse from the leaves. The trunk axes turn together.
static void surge(Plant m, mjData *d, const Branch *base, Input v, Input x, row *F) {
	block W[V]={0},C[V]={0},P[V]={0},T[V]={0};
	RANGE (i,3,V) {
		int b=i<6?5:i,p=i<6?0:m->dof_parentid[i];
		block e=*(const block *)(d->cdof+6*i), w=e*v[i];
		W[b]+=W[p]+w;
		C[b]+=C[p]+cross(W[p],w)*DT+e*(x[i]-v[i]);
	}
	for (int i=V-1;i>=3;i--) {
		int b=i<6?5:i,p=i<6?0:m->dof_parentid[i];
		block a=*(const block *)base[i];
		P[b]+=a*v[i];
		T[b]+=a*(x[i]-v[i])+cross(W[p]+W[b],a)*(DT*v[i]);
		// A free spin appears twice in each downstream centripetal term.
		if (p) P[p]+=(p==5 ? 2. : 1.)*P[b],T[p]+=T[b];
	}
	RANGE (i,3,V) {
		int b=i<6?5:i,p=i<6?0:m->dof_parentid[i];
		block a=*(const block *)base[i], e=*(const block *)(d->cdof+6*i);
		block q=cross(e,T[b])+cross(C[p],a)
		         +DT*(cross(W[p],cross(W[p],a))+2.*cross(cross(W[p],e),P[b]));
		block r=(cross(i<6 ? W[b] : W[p],a)+cross(e,P[b]))*(DT*(i<6 ? 1 : 2));
		int h=i>=6 ? i : 0, body=m->dof_bodyid[h];
		double mass=m->body_subtreemass[body];
		block arm={0};
		FOR(k,3) arm[k]=d->subtree_com[3*body+k]-d->subtree_com[3+k];
		FOR(u,V) {
			int j;
			block y;
			if (u<DIAG(h)) {
				j=chain(m,h)[u];
				Input s=d->cdof+6*j;
				y=(block){s[3],s[4],s[5]}+cross(*(const block *)s,arm);
			} else {
				j=h+u-DIAG(h);
				if (j>=V || DIAG(j)<DIAG(h) || chain(m,j)[DIAG(h)]!=h) break;
				y=*(const block *)base[j]/mass;
			}
			double l=0,z=0;
			FOR (k,3) l+=y[k]*q[k],z+=y[k]*r[k];
			F[j][i]-=l;
			F[j][i+V]-=z;
		}
	}
}

static inline void update(double *restrict a, double c, const double *restrict b) {
	FOR (k, 4)
		((block *)a)[k] -= c * ((const block *)b)[k];
}
static inline void solve(Plant m, Branch *lhs, double *restrict x, row *F) {
	// Pack trunk columns and RHS in two vectors.
	block roots[6][2];
	FOR (u, 6) {
		roots[u][0] = *(block *)lhs[u];
		roots[u][1] = (block){lhs[u][4], lhs[u][5], 0, lhs[u][15]};
	}
	for (int i = V - 1; i >= 6; i--) {
		int n = DIAG(i), *path = chain(m,i);
		double *p = lhs[i], inv = 1 / fmax(1e-10, p[n]);
		x[i] = p[15] * inv;
		for (int u = n - 1; u >= 6; u--) {
			double *dst = lhs[path[u]];
			double c = p[u] * inv;
			FOR (k, 4) if (k != 2 || u >= 8)
				((block *)dst)[k] -= c * ((block *)p)[k];
		}
		block tail = {p[4], p[5], 0, p[15]};
		FOR (u, 6) {
			roots[u][0] -= p[u] * inv * *(block *)p;
			roots[u][1] -= p[u] * inv * tail;
		}
		p[n] = inv;
	}
	FOR (u, 6) {
		*(block *)lhs[u] = roots[u][0];
		lhs[u][4] = roots[u][1][0];
		lhs[u][5] = roots[u][1][1];
		lhs[u][15] = roots[u][1][3];
	}
	for (int i = 5; i >= 0; i--) {
		double *p = lhs[i], inv = 1 / fmax(1e-10, p[i]);
		x[i] = p[15] * inv;
		for (int u = i - 1; u >= 0; u--)
			update(lhs[u], p[u] * inv, p);
		p[i] = inv;
	}
	FOR (i, V) {
		int n = DIAG(i), *path = chain(m,i);
		double *p = lhs[i];
		for (int u = n - 1; u >= 0; u--)
			x[i] -= p[u] * p[n] * x[path[u]];
	}
	if (!F) return;
	float factor[V][16];
	// Gather contiguous descendants before ascending.
	int end[V] = {0};
	for (int i = V - 1; i >= 0; i--) {
		if (!end[i]) end[i] = i + 1;
		if (i && !end[m->dof_parentid[i]]) end[m->dof_parentid[i]] = end[i];
		int n = DIAG(i);
		FOR (u, n) factor[i][u] = lhs[i][u] * lhs[i][n];
		lanes y[N / 8];
		memcpy(y, F[i], sizeof y);
		for (int j = end[i] - 1; j > i; j--) {
			float a = factor[j][n];
			FOR (k, N / 8)
				y[k] -= a * ((lanes *)F[j])[k];
		}
		memcpy(F[i], y, sizeof y);
	}
	FOR (i, V) {
		int n = DIAG(i), *path = chain(m,i);
		double *p = lhs[i];
		lanes y[N / 8];
		FOR (k, N / 8)
			y[k] = (float)p[n] * ((lanes *)F[i])[k];
		for (int u = n - 1; u >= 0; u--) {
			float a = factor[i][u];
			FOR (k, N / 8)
				y[k] -= a * ((lanes *)F[path[u]])[k];
		}
		memcpy(F[i], y, sizeof y);
	}
}

// Residual outside the requested fraction of the joint's travel.
static inline double stop(Plant m, int j, double x, double scale, double pad) {
	Input a = m->jnt_range + 2 * (j + 1);
	double margin = (.5 - scale) * (a[1] - a[0]) + pad;
	return x - fmax(a[0] + margin, fmin(x, a[1] - margin));
}

static inline double excess(double v, int j, double fraction, Drives drives) {
	return v - lim(v, fraction * drives[1][j]);
}
static inline double limit(Drives drives, int j, double v) {
	return fmax(0, fmin(drives[0][j], drives[2][j] * (1 - fabs(v) / drives[1][j])));
}
// Dense limb contacts use slot zero for the RHS.
typedef double Dense[40];
static inline void outer(double *restrict row, double c, Input data, int last) {
	FOR (k, last / 4 + 1)
		((block *)row)[k] += c * ((const block *)data)[k];
}

// Test eight unilateral residual signs together and update in order.
static inline int changes(mjData *d, int first, Input x, int *state, int *index) {
	int count = first, i = first;
	for (; i + 8 <= d->nefc; i += 8) {
		Input J = d->efc_J + i * V;
		double sum[8] = {0};
		FOR (j, V) FOR (k, 8) sum[k] += J[k * V + j] * x[j];
		FOR (k, 8) {
			index[count] = i + k;
			count += (d->efc_aref[i + k] > sum[k]) != state[i + k];
		}
	}
	for (; i < d->nefc; i++) {
		index[count] = i;
		count += (d->efc_aref[i] > mju_dot(d->efc_J + i * V, x, V)) != state[i];
	}
	return count;
}

// Preserve update order within each foot.
__attribute__((optimize("no-associative-math")))
static void four(Branch *L, const int *path, Branch *r, Input w) {
	FOR (k,15) {
		block a[4];
		memcpy(a,L[path[k]],sizeof a);
		FOR (t,4) FOR (j,4)
			a[j]-=w[t]*r[t][k]*((block *)r[t])[j];
		memcpy(L[path[k]],a,sizeof a);
	}
}

// Each active set uses the tree unless two limbs touch.
static int impulse(Plant m, mjData *d, const Branch *base) {
	int n = d->nefc, f = d->nf, joint_rows = f + d->nl;
	if (!f || d->ne || n > 384 || d->nJ != n * V) return 0;

	int dense=0;
	FOR (c,d->ncon) dense |= d->contact[c].geom[0] && d->contact[c].geom[1];
	int state[384]={0},end[384],index[384];
	FOR (i,joint_rows) {
		int j=d->efc_id[i];
		end[i]=i<f ? j : m->jnt_dofadr[j];
		index[i]=i;
	}
	RANGE (i,joint_rows,n) {
		int b = V - 1;
		while (b && !d->efc_J[i * V + b]) b--;
		end[i] = b;
	}
	_Alignas(32) Dense A[V], T[V];
	_Alignas(32) Branch L[V], Y[V];
	double x[V];
	if (dense) {
		memset(A,0,sizeof A);
		FOR (i, V) {
			FOR (k, m->M_rownnz[i]) A[i][1 + chain(m,i)[k]] = base[i][k];
			A[i][0] = d->qfrc_actuator[i] - d->qfrc_bias[i];
		}
	} else {
		memcpy(L, base, sizeof L);
		FOR (i,V) L[i][15] = d->qfrc_actuator[i] - d->qfrc_bias[i];
	}
	mju_copy(x, d->qacc_warmstart, V);
	FOR (pass, 20) {
		int changed = 0, count = changes(d, joint_rows, x, state, index);
		FOR (u, count) {
			int i = index[u];
			int b = end[i], prev = state[i];
			Input J = d->efc_J + i * V;
			double w = d->efc_D[i], a = d->efc_aref[i];
			double z = i < joint_rows ? w * (a - J[b] * x[b]) : !prev;
			double cap = i < f ? d->efc_frictionloss[i] : 0;
			int current = i < f ? (z > cap ? 2 : z < -cap ? -2 : 1) : z > 0;
			if (current * prev == -4) current = 1;
			if (current == prev) continue;
			changed = 1;
			state[i] = current;
			double h = w * ((current == 1) - (prev == 1));
			if (i < joint_rows) {
				double *r = dense ? A[b] : L[b];
				r[dense ? b+1 : DIAG(b)] += h;
				r[dense ? 0 : 15] += (h * a + cap * (current / 2 - prev / 2)) * J[b];
			} else if (dense) {
				Dense act = {a};
				mju_copy(act + 1, J, b + 1);
				FOR (k, b + 1) if (J[k]) outer(A[k], h * J[k], act, k + 1);
			} else {
				const int *path=chain(m,b);
				Branch r[4];
				int foot=b==30 || b==36;
				int group=foot && u+3<count && end[index[u+1]]==b &&
					end[index[u+2]]==b && end[index[u+3]]==b;
				double scale[4]={-h};
				if (foot) FOR (t,group ? 4 : 1) {
					// The root, waist and one leg in tree order.
					int v=index[u+t];
					Input p=d->efc_J+v*V;
					memcpy(r[t],p,48);
					memcpy(r[t]+6,p+22,24);
					memcpy(r[t]+9,p+b-5,48);
					r[t][15]=d->efc_aref[v];
					if (t) {
						state[v]=!state[v];
						scale[t]=state[v] ? -d->efc_D[v] : d->efc_D[v];
					}
				} else {
					memset(r,0,sizeof(Branch));
					FOR (k,m->M_rownnz[b]) r[0][k]=J[path[k]];
					r[0][15]=a;
				}
				if (group) {
					four(L,path,r,scale);
					u+=3;
				} else FOR (k,m->M_rownnz[b]) update(L[path[k]],-h*r[0][k],r[0]);
			}
		}
		if (!changed) {
			mju_copy(d->qacc, x, V);
			return 1;
		}
		if (!dense) {
			memcpy(Y,L,sizeof Y);
			solve(m,Y,x,NULL);
			continue;
		}
		memcpy(T, A, sizeof T);
		// Eliminate distal joints first, checking for new couplings.
		for (int i = V - 1; i >= 0; i--) {
			double *p = T[i], inv = 1 / p[i + 1];
			FOR (k, i) if (p[k + 1]) outer(T[k], -inv * p[k + 1], p, k + 1);
			p[i + 1] = inv;
		}
		FOR (i, V) {
			Input p = T[i];
			double u = p[0];
			FOR (k, i) u -= p[k + 1] * x[k];
			x[i] = u * p[i + 1];
		}
	}
	return 0;
}

// Screen limb boxes against plane 0. Use native self-contact.
static void collisions(mjModel *m,mjData *d) {
	if (m->ngeom!=32 || m->geom_type[0]!=mjGEOM_PLANE || mjcb_contactfilter ||
		(m->opt.disableflags & (mjDSBL_CONTACT|mjDSBL_FILTERPARENT|mjDSBL_CONSTRAINT)) ||
		d->geom_xmat[2] || d->geom_xmat[5] || d->geom_xmat[8]!=1 || d->geom_xpos[2])
		return mj_collision(m,d);
	block lo[32], hi[32];
	RANGE (g,1,32) {
		if (m->geom_type[g]!=mjGEOM_CAPSULE && m->geom_type[g]!=mjGEOM_SPHERE) return mj_collision(m,d);
		Input p=d->geom_xpos+3*g, r=d->geom_xmat+9*g, s=m->geom_size+3*g;
		block x={p[0],p[1],p[2],0}, t={fabs(r[2]),fabs(r[5]),fabs(r[8]),0};
		block a=t*s[1]+(s[0]+1e-7);
		lo[g]=x-a;
		hi[g]=x+a;
	}
	RANGE (g,2,32) RANGE (h,1,m->body_geomadr[m->geom_bodyid[g]]) {
		__auto_type gap=(lo[g]>hi[h]) | (hi[g]<lo[h]);
		if (gap[0]|gap[1]|gap[2]) continue;
		int a=m->geom_bodyid[h], b=m->geom_bodyid[g];
		if (m->body_parentid[b]==a) continue;
		int skip=0;
		FOR (i,m->nexclude) skip |= m->exclude_signature[i]==(a<<16)+b;
		if (skip) continue;
		int u=m->geom_type[h], v=m->geom_type[g];
		mjPreContact pair[2];
		if (u<=v ? mjCOLLISIONFUNC[u][v](m,d,pair,h,g,0) :
				   mjCOLLISIONFUNC[v][u](m,d,pair,g,h,0)) return mj_collision(m,d);
	}
	// Clear the arena and keep geom order.
	m->opt.disableflags |= mjDSBL_CONTACT;
	mj_collision(m,d);
	m->opt.disableflags &= ~mjDSBL_CONTACT;
	RANGE (g,1,32) if (lo[g][2]<=0) {
		mjPreContact pair[2];
		int count=mjCOLLISIONFUNC[mjGEOM_PLANE][m->geom_type[g]](m,d,pair,0,g,0);
		FOR (i,count) {
			Input f=m->geom_friction+(m->geom_priority[g]?3*g:0);
			mjContact c={.dist=pair[i].dist,.frame={0,0,1},.geom={0,g},.geom2=g,
				.flex={-1,-1},.elem={-1,-1},.vert={-1,-1},.efc_address=-1,
				.friction={f[0],f[0],f[1],f[2],f[2]},.dim=m->geom_condim[0]};
			c.exclude=c.dist>=0;
			mju_copy3(c.pos,pair[i].pos);
			mju_copy(c.solref,m->geom_solref+g*mjNREF,mjNREF);
			mju_copy(c.solimp,m->geom_solimp+g*mjNIMP,mjNIMP);
			c.frame[3]=pair[i].tangent[0];
			c.frame[4]=m->geom_type[g]==mjGEOM_SPHERE?1:pair[i].tangent[1];
			mju_normalize3(c.frame+3);
			mju_cross(c.frame+6,c.frame,c.frame+3);
			if (mj_addContact(m,d,&c)) return;
		}
	}
}
// Reuse geometry and inertia for other commands.
enum { PLAN = -1, ALTERNATE = 0, FIRST = 1 };
static int forces(mjModel *m, mjData *d, Drives drives, double *dv, int stage) {
	if (stage != ALTERNATE) {
		mj_checkPos(m, d);
		mj_checkVel(m, d);
		geometry(m, d);
		mj_makeM(m, d);
		collisions(m,d);
		mj_makeConstraint(m, d);
		mj_comVel(m, d);
		mj_referenceConstraint(m, d);
		mj_rne(m, d, 0, d->qfrc_bias);
	}

	_Alignas(32) Branch T[V] = {0};
	double rhs[V], dt = m->opt.timestep;
	FOR (i, V) mju_copy(T[i], d->M + m->M_rowadr[i], m->M_rownnz[i]);
	FOR (j, 31) {
		double v = d->qvel[6 + j], cap = limit(drives, j, v);
		double force = KP(j) * (d->ctrl[j] - d->qpos[j + 7]) + VBIAS(j) * v;
		if (stage != PLAN) {
			// Include encoder offsets and torque limits in covariance.
			force += m->actuator_biasprm[10*j];
			m->actuator_forcerange[2*j] = -(CAP(j) = cap);
			d->actuator_force[j] = lim(force, cap);
		}
		d->qfrc_actuator[6 + j] = lim(force, cap);
	}
	int active = impulse(m, d, T);
	if (active) mj_mulM(m, d, rhs, d->qacc);
	else {
		// Only the native solver needs a mass factor.
		mj_factorM(m, d);
		mj_fwdAcceleration(m, d);
		mj_fwdConstraint(m, d);
		mju_add(rhs, d->qfrc_smooth, d->qfrc_constraint, V);
	}
	mj_checkAcc(m, d);
	FOR (i, V) T[i][15] = rhs[i];
	// implicitfast omits the velocity derivative at saturation.
	FOR (j, 31) if (fabs(d->qfrc_actuator[j + 6]) < limit(drives, j, d->qvel[j + 6]))
		T[j + 6][DIAG(j+6)] -= dt * VBIAS(j);
	solve(m, T, dv, NULL);
	return active;
}

int predict(mjModel *m, mjData *d, Drives drives, int stage) {
	double dv[V], dt = m->opt.timestep;
	int direct = forces(m, d, drives, dv, stage);
	FOR (i, mjNWARNING) if (d->warning[i].number) return -1;
	mju_addToScl(d->qvel, dv, dt, V);
	mj_integratePos(m, d->qpos, d->qvel, dt);
	d->time += dt;
	mju_copy(d->qacc_warmstart, d->qacc, V);
	return direct;
}

static int tick(mjModel *m, mjData *d, Drives drives) {
	return predict(m, d, drives, PLAN) >= 0;
}

// Test IEEE binary32 even with finite-math optimizations.
static uint32_t bits(float f) {
	uint32_t value;
	memcpy(&value, &f, sizeof value);
	return value;
}
static __attribute__((noinline)) int advance(mjModel *m, mjData *d, Node *n, Input K, int exact, int wheel, double mu, int sample_momentum, Drives drives, Sole sole, int posture) {
	row *F = n->F;
	memset(F, 0, sizeof(n->F));
	if (exact) {
		// Reuse implicitfast geometry, inertia and bias.
		mju_copy(d->ctrl, n->u, 31);
		mju_zero(d->qacc_warmstart, V);
		if (!tick(m, d, drives)) return 0;
	} else {
		geometry(m, d);
		mj_comVel(m, d);
		mj_makeM(m, d);
		mj_rne(m, d, 0, d->qfrc_bias);
	}
	double x[V];
	_Alignas(32) Branch base[V] = {0}, lhs[V];
	mju_copy(x, n->v, V);
	// Compute M*v and its velocity derivative together.
	FOR (i, V) {
		int r = m->M_rowadr[i], q = DIAG(i);
		Input t = d->M + r;
		double acc = t[q] * x[i] - DT * d->qfrc_bias[i];
		base[i][q] = t[q];
		F[i][V + i] = t[q];
		FOR (l, q) {
			int j = m->M_colind[r + l];
			base[i][l] = t[l];
			F[i][V + j] = F[j][V + i] = t[l];
			acc += t[l] * x[j];
			base[j][15] += t[l] * x[i];
		}
		base[i][15] = acc;
		if (i < 6) continue;
		double gap = stop(m, i - 6, n->q[i + 1] + DT * .6 * n->v[i], .5, 0);
		if (gap) {
			double k = i >= 22 ? 1.2 : .5;
			base[i][q] += k;
			base[i][15] += k * (.6 * n->v[i] - gap / DT);
			F[i][i] -= k / DT;
		}
	}
	// Refresh world momentum rows from the six trunk columns.
	if (sample_momentum) {
		double M[6][V], arm[3];
		FOR (b, 6)
			FOR (i, V)
				M[b][i] = i < b ? base[b][i] : base[i][b];
		mju_sub3(arm, d->xpos + 3, d->subtree_com + 3);
		mju_scl(*n->J, *M, 1 / MASS, 3 * V);
		mju_mulMatMat(*n->L, d->xmat + 9, M[3], 3, 3, V);
		FOR (i, V)
			n->L[2][i] += arm[0] * M[1][i] - arm[1] * M[0][i];
		FOR (k, 2)
			FOR (i, V)
				n->L[1 - k][i] += (1 - 2 * k) * (arm[2] * M[k][i] - arm[k] * M[2][i]);
	}
	// Sample soles first, then limb capsules.
	double J[64][3][V], point[64][3], force[V][2] = {0};
	_Alignas(32) Branch local[64][3];
	int ids[64], support[64], contacts = 0, nfoot = 0;
	int end = n->q[2] < .8 || wheel ? m->ngeom : 1;
	for (int g = -1; g < end && contacts <= 62; g++) {
		int is_foot = g < 1, id = is_foot ? sole.ankle[g + 1] : m->geom_bodyid[g];
		if (!is_foot && (m->geom_priority[g] || !m->geom_contype[g])) continue;
		Input p = is_foot ? d->xpos + 3 * id : d->geom_xpos + 3 * g;
		Input R = is_foot ? d->xmat + 9 * id : d->geom_xmat + 9 * g;
		double h = is_foot ? 0 : m->geom_size[3 * g + 1];
		FOR (c, is_foot ? 4 : h ? 2 : 1) {
			double *pt = point[contacts];
			if (is_foot) {
				mju_mulMatVec3(pt, R, (double[3]){sole.center + (c % 2 ? .95 : -.95) * sole.half_length, c < 2 ? sole.width : -sole.width, -sole.depth});
				mju_addTo3(pt, p);
			} else {
				FOR (k, 3)
					pt[k] = p[k] + (c ? h : -h) * R[3 * k + 2];
				pt[2] -= m->geom_size[3 * g];
			}
			int hand = wheel == 2 && (id == m->jnt_bodyid[9] || id == m->jnt_bodyid[16]);
			if (pt[2] > (is_foot ? .1 : hand ? .085 : .045)) continue;
			mj_jac(m, d, *J[contacts], NULL, pt, id);
			int i = id == 1 ? 5 : m->body_dofadr[id];
			int *path = chain(m,i);
			memset(local[contacts], 0, sizeof local[contacts]);
			FOR (a, 3)
				FOR (l, m->M_rownnz[i])
					local[contacts][a][l] = J[contacts][a][path[l]];
			support[contacts] = is_foot || hand;
			ids[contacts++] = id;
			nfoot += is_foot;
		}
	}
	double f[V], damp[V], cap[V], drag[V];
	RANGE (i, 6, V) {
		int j = i - 6;
		double kp = DT * KP(j), kd = -DT * VBIAS(j), v = n->v[i];
		drag[i] = .35 * kd + .004 * kp;
		damp[i] = .65 * kd + .004 * kp;
		f[i] = kp * (n->u[j] - n->q[i + 1]) - drag[i] * v;
		cap[i] = DT * limit(drives, j, v);
	}
	// The last iteration also computes command derivatives.
	int passes = exact || n->q[2] < .75 || wheel || !nfoot ? 4 : 3;
	FOR (iter, passes) {
		int last = iter == passes - 1;
		memcpy(lhs, base, sizeof base);
		RANGE (i, 6, V) {
			double ratio = fmin(1., cap[i] / (fabs(f[i] - damp[i] * x[i]) + 1e-6));
			lhs[i][DIAG(i)] += ratio * damp[i];
			lhs[i][15] += ratio * f[i];
			if (last) {
				double gain = ratio * mix(1, ratio, K[40]), spring = gain * (DT * KP(i - 6));
				F[i][V + i] -= gain * drag[i];
				// Use midpoint free motion for lost propulsion gain.
				int j = i - 6;
				// Preserve leg response in hand support.
				if (!wheel && ratio < 1 && cap[i] > 0 && cap[i] < DT * drives[0][j] && j >= 19 && (j - 19) % 6 < 4) {
					double a = DT * drives[2][j] / drives[1][j];
					if ((f[i] - damp[i] * x[i]) * n->v[i] > 0) {
						a = -a / (1 + .5 * a * m->dof_invweight0[i]);
						spring *= ratio;
					} else {
						// Bound braking by initial speed error.
						a = fmin(a, 1 / m->dof_invweight0[i]);
					}
					F[i][V + i] += (1 - gain) * a;
				}
				F[i][i] -= spring;
				if (i >= 8) F[i][X + column(i - 6)] = spring;
			}
		}
		// The last detailed solve affects only the derivative. Use each
		// active pyramid ray with its normal, keeping some corner damping
		// as contact can change over the rest of the hold.
		double covered[2]={0};
		// Require measured grip loss relative to the initial estimate.
		double gain=.85*sat((.6-m->geom_friction[3*m->body_geomadr[sole.ankle[0]]])/.15);
		if (last && exact && !wheel && n->q[2]>.75 && gain && d->nJ==V*d->nefc)
			FOR (c,d->ncon) {
				mjContact *p=d->contact+c;
				int g=p->geom[1], h=p->efc_address;
				if (*p->geom || h<0 || p->dim!=3 || !m->geom_priority[g]) continue;
				int id=m->geom_bodyid[g], b=m->body_dofadr[id];
				int width=m->M_rownnz[b], *path=chain(m,b);
				Input J=d->efc_J+h*V, a=d->efc_KBIP+4*h;
				double rate=.5*a[0]*a[2]/a[1];
				FOR (k,4) {
					Input r=J+k*V;
					double w=d->efc_D[h+k], f=w*(d->efc_aref[h+k]-mju_dot(r,d->qacc,V));
					if (f<=0) continue;
					covered[id==sole.ankle[1]]+=f;
					Branch row={0};
					FOR (l,width) row[l]=r[path[l]];
					FOR (u,width) {
						int i=path[u];
						double z=.2*gain*w*sat(f*.25)*row[u];
						update(lhs[i],-z,row);
						FOR (l,V) F[i][l]-=z*rate*(J[l]+J[V+l]);
					}
				}
			}
		FOR (i,2) covered[i]=gain*sat(covered[i]/80);
		FOR (c, contacts) {
			double vel[3], (*j)[V] = J[c];
			mju_mulMatVec(vel, *j, x, 3, V);
			int id = ids[c], is_foot = c < nfoot;
			double cs = support[c] ? K[28] : fmin(1350.,220./m->body_invweight0[2*id]);
			double rate = support[c] ? K[29] : 26;
			// Smoothed unilateral normal force and slip-dependent friction.
			double y = vel[2] + rate * point[c][2];
			double e = sqrt(y * y + K[30]);
			double fn = cs * (e - y);
			double k = fn / e;
			double t = fmin(K[26], (is_foot ? mu : .74) * fn / sqrt(.0001 + vel[0] * vel[0] + vel[1] * vel[1]));
			double slip = t < K[26] && fn > 1 ? K[37] / e : 0;
			if (is_foot) {
				double keep=1-covered[id==sole.ankle[1]];
				t*=keep;
				k*=keep;
			}
			int b = id == 1 ? 5 : m->body_dofadr[id];
			int *path = chain(m,b);
			Branch *r = local[c];
			// k * (e + vz) = fn + k * vz, the normal force RHS.
			r[2][15] = e + vel[2];
			FOR (u, m->M_rownnz[b]) {
				int i = path[u];
				double a = DT * t * r[0][u], h = DT * t * r[1][u], z = DT * k * r[2][u];
				// Keep lower blocks and RHS.
				FOR (l, 4) if (l == 3 || 4 * l <= u)
					((block *)lhs[i])[l] += a * ((block *)r[0])[l] + h * ((block *)r[1])[l] + z * ((block *)r[2])[l];
				if (last) {
					FOR (l, 2)
						force[i][l] += DT * fn * j[l][i];
					z -= slip * (a * vel[0] + h * vel[1]);
					FOR (l, V)
						F[i][l] -= rate * z * j[2][l];
				}
			}
		}
		if (last) {
			// Differentiate the combined normal and gravity loads.
			RANGE (b, 3, V) {
				// Translation rows contain mass times the COM Jacobian.
				FOR (l, 2)
					force[b][l] -= 9.81 * DT * base[b][l];
				for (int a = b; a >= 3; a = m->dof_parentid[a]) {
					double k = d->cdof[6 * a] * force[b][1] - d->cdof[6 * a + 1] * force[b][0];
					F[a][b] += k;
					if (a != b) F[b][a] += k;
				}
			}
		}
		if (last && posture) surge(m,d,base,n->v,x,F);
		solve(m, lhs, x, last ? F : NULL);
	}
	if (!exact) {
		// End a diverging forecast at the last valid state.
		if (bits(mju_dot(x, x, V)) > bits(4096.f)) return 0;
		mju_copy(d->qvel, x, V);
		mj_integratePos(m, d->qpos, x, DT);
	}
	return 1;
}
// Fold q' = q + DT v' into velocity blocks.
#define PROJECT(out,seed,data,len,a,width) do { \
	lanes z[width]; \
	memcpy(z, seed, sizeof z); \
	FOR (j, len) { \
		float coeff = (a); \
		FOR (k, width) z[k] += coeff * ((const lanes *)(data)[j])[k]; \
	} \
	memcpy(out, z, sizeof z); \
} while (0)

// Riccati step. Float P, double trajectories.
static int backward(Plant m, Node *n, const Node *map, Ref ref, row *P, int last, int stage, Input K, Drives motors) {
	int first = !stage;
	row *F = n->F;
	double low = ref.low;
	_Alignas(64) row G[V];

	if (!last) {
		// Hold upper targets on alternate late upright stages.
		int nu = ref.gait && !low && stage > 6 && (stage & 1) ? 12 : U;

		const row zero = {0};
		FOR (i, V) {
			float *v = P[V + i];
			add(v, DT, P[i]);
			FOR (j, V) v[V + j] += (float)DT * v[j];
			PROJECT(G[i], zero, F, V, v[V + j], 13);
			FOR (j, V) {
				G[i][j] += v[j];
				v[j] = .5f * (v[j] + G[i][j]);
			}
			v[V] = G[i][B] = v[B];
		}
		if (!first) {
			// Midpoint plus transpose. Keep gradient.
			FOR (i, V) {
				float g = P[i][B];
				PROJECT(P[i] + V, zero, P + V, V, F[j][i], 5);
				P[i][B] += g;
			}
			FOR (i, V) FOR (j, V) P[i][j] += P[i][V + j] + P[j][V + i];
			RANGE (i, V, B) PROJECT(P[i], zero, G, V, F[j][i], 10);
		}
		FOR (i, nu) PROJECT(P[X + i], zero, G, V, F[j][X + i], 13);
		// Extrapolate rising speed by 10 ms. Check delayed speed and joint travel with all motor couplings.
		double gain=.35*ref.brake;
		if (gain && stage < 4) RANGE (i,8,V) {
			int j=i-6;
			double a=n[1].v[i]-n->v[i], v=n[1].v[i]+.5*a;
			if (v*a<=0 || fabs(v)<.5*motors[1][j]) continue;
			double e=excess(v,j,.83,motors), h=stop(m,j,n[1].q[i+1]+DT*v,.5,0)/DT;
			int hit=h*v>e*v;
			if (!hit && !e) continue;
			row r;
			FOR (k,N) r[k]=(1.5+hit)*F[i][k];
			if (hit) r[i]+=1/DT;
			r[V+i]-=.5;
			r[B]=hit ? h : e;
			RANGE (k,first ? X : 2,N)
				if (k!=B) add(P[k],gain*r[k],r);
		}
		FOR (i, nu) {
			int k = i + X, j = motor(i);
			// Effort scaling and diagonal damping.
			float w = fminf(2.65, KP(j) / CAP(j)), *u = P[k];
			if (ref.prev) {
				double beta = (first ? 1.75 : 1.) * mix(low, 1, K[39]) * (22 * w * w + 1.8);
				u[k] += beta;
				u[B] += beta * (n->u[j] - ref.prev[j]);
			}
			double penalty = (K[19] * w * w + K[20]) * (1 + 1.2 * low);
			u[k] += K[21] * penalty;
			u[B] += penalty * (n->u[j] - n->desired[i]);
		}
		if (nu < U) memset(n->F + nu, 0, (U - nu) * sizeof(*n->F));
		// Factors for forward substitution.
		for (int k = X + nu - 1; k >= X; k--) {
			if (bits(P[k][k]) - 0x00800000u >= 0x7f000000u) return 0;
			float inv = -1 / P[k][k];
			FOR (i, N) G[k - X][i] = P[k][i] * inv;
			if (k>X) {
				add(P[k-1], P[k-1][k], G[k-X]);
				if (bits(P[k-1][k-1]) - 0x00800000u >= 0x7f000000u) return 0;
				inv = -1 / P[k-1][k-1];
				FOR (i, N) G[k-1-X][i] = P[k-1][i] * inv;
				RANGE (i,X,k-1) {
					float w=P[i][k], u=P[i][k-1] + w*G[k-X][k-1];
					FOR (j,N) {
						P[i][j]+=w*G[k-X][j];
						P[i][j]+=u*G[k-X-1][j];
					}
				}
				k--;
			}
		}
		FOR (i, nu) {
			PROJECT(F[i], G[i], F, i, G[i][X + j], 10);
			int invalid = 0;
			FOR (j, X) invalid |= (bits(F[i][j]) << 1) >= 0xff000000u;
			if (invalid) return 0;
		}
		if (!first) {
			RANGE (i, V, B) PROJECT(P[i], P[i], G, nu, P[X + j][i], 10);
			FOR (j, nu) G[j][V] = G[j][B];
			FOR (i, V) {
				P[i][V] = P[i][B];
				PROJECT(P[i], P[i], G, nu, P[X + j][i], 5);
				P[i][B] = P[i][V];
				FOR (j, V) P[i][V + j] = P[V + j][i];
			}
		}
	} else
		memset(P, 0, B * sizeof(row));
	if (first) return 1;
	row x = {0};
	error(m, x, ref.q, ref.v, n->q, n->v);
	FOR (k, 2)
		x[k] -= ref.drift[k];
	// Position and velocity share the same six body groups.
	const double scale[] = {ref.gait ? 20 : 9, 0, 4, 1.8, 1.5, 3};
	FOR (i, B) {
		int j = i % V, g = j < 6 ? (j >= 2) + (j >= 3) : j < 22 ? 5 : j < 25 ? 4 : 3;
		float w = K[g] * (1 + scale[g] * low);
		if (i >= V) w *= K[6 + (j >= 6)];
		P[i][i] += w;
		P[i][B] += x[i] * w;
	}
	if (low || ref.limb)
		FOR (b, 10)
			FOR (k, 3) {
				const float *a = n->marker[b][k];
				if (!ref.gait) {
					cost(P, a, low * 300 + ref.limb, V);
					continue;
				}
				// Root motion cancels. Only legs share the waist columns.
				int l = b < 4 ? 22 : b < 7 ? 8 : 15, h = b < 4 ? V : l + 7;
				float speed = 0, w = low * 545 + ref.limb;
				RANGE (j, l, h) speed += a[j] * x[V + j];
				// Average the squared separation over 90 ms at constant rate.
				RANGE (i, l, h) if (a[i]) {
					float z = w * a[i], *p = P[i], *v = P[i + V];
					RANGE (j, l, h) {
						float c = z * a[j];
						p[j] += c;
						p[V + j] += .045f * c;
						v[j] += .045f * c;
						v[V + j] += .0027f * c;
					}
					p[B] += z * (a[B] + .045f * speed);
					v[B] += z * (.045f * a[B] + .0027f * speed);
				}
			}
	// Both ankle angular maps share the floating trunk and waist axes.
	if (ref.pelvis[2] > 0) FOR (k, 2) {
		row j = {0};
		FOR (i, 25) j[i] = n->feet[0][3 + k][i];
		j[B] = (2 * k - 1) * ref.pelvis[1 - k];
		cost(P, j, ref.pelvis[2] * K[2] * K[4] / (K[2] + K[4]), 25);
	}
	// Penalize predicted overtravel.
	RANGE (i, 8, V) {
		// Keep the planned speed below the drive's taper.
		double v = n->v[i], dv = excess(v, i - 6, .875, motors);
		if (dv) {
			P[V + i][V + i] += 1;
			P[V + i][B] += dv;
		}
		double lead = .024 * (1 - low);
		double gap = stop(m, i - 6, n->q[i + 1] + lead * v, .48 - .044 * low, 0);
		if (gap) {
			row r = {0};
			r[i] = 1;
			r[i + V] = lead;
			r[B] = gap;
			cost(P, r, 1400 - 1220 * low, B);
		}
	}
	FOR (b, 2)
		FOR (k, 6)
			cost(P, n->feet[b][k], k >= 3 ? K[10] : K[k == 2 ? 8 : 9] * (1 - .62 * low), V);
	// Relative foot spacing cancels common drift.
	if (ref.gait && low < .10) {
		double v[3];
		mju_sub3(v, ref.p[3], ref.p[6]);
		double distance = mju_normalize3(v), gap = fmin(.165, .9 * distance);
		row j = {0};
		j[B] = gap - distance;
		FOR (k, 3) {
			add(j, v[k], n->feet[1][k]);
			add(j, -v[k], n->feet[0][k]);
		}
		if (j[B] > 0 && gap >= .06) cost(P, j, 6800, V);
	}
	// Track yaw momentum about the loaded ankle using the moving COM lever.
	if (ref.spin) {
		int b = ref.spin < 0;
		double vx = mju_dot(n->J[0], n->v, V), vy = mju_dot(n->J[1], n->v, V);
		row h = {0};
		FOR (i, V) {
			double xj = n->J[0][i], yj = n->J[1][i];
			h[i] = (xj - n->feet[b][0][i]) * vy - (yj - n->feet[b][1][i]) * vx;
			h[V + i] = n->L[2][i] / MASS + ref.pivot[0] * yj - ref.pivot[1] * xj;
			h[B] += h[i] * x[i] + h[V + i] * x[V + i];
		}
		cost(P, h, fabs(ref.spin) * (last ? 1250 : 400), B);
	}
	// Include COM angular momentum in capture error. Weight the terminal more.
	FOR (k, 2) {
		Input J = map->J[k], L = map->L[1 - k];
		row j = {0};
		// Share the capture map with the momentum reference.
		double base = ref.icp[k] + ref.drift[k];
		FOR (i, V) {
			double spin = (1 - 2 * k) * L[i];
			base += J[i] * x[i] - ref.gamma * (J[i] + (1 - ref.tumble) * spin / 30) * ref.v[i];
			j[i] = J[i];
			j[i + V] = K[15] * (J[i] + spin / K[16]);
			j[B] += j[i] * x[i] + j[i + V] * x[i + V];
		}
		j[B] -= ref.gain * base;
		FOR (b, 2)
			add(j, -K[13] * ref.locked[b], n->feet[b][k]);
		// Linearize angular momentum about the pivot including vertical motion.
		if (ref.turn) {
			double z = ref.com[2], arm = ref.com[k] - ref.drift[k] - ref.pivot[k];
			double speed = mju_dot(n->J[k], n->v, V), vz = mju_dot(n->J[2], n->v, V);
			double w = ref.turn;
			row h = {0};
			FOR (i, V) {
				double s = (1 - 2 * k) * n->L[1 - k][i] / MASS;
				h[i] = (speed * n->J[2][i] - vz * n->J[k][i]) * .42;
				h[i + V] = (z * n->J[k][i] - arm * n->J[2][i] + s) * .42;
				h[B] += h[i] * x[i] + h[i + V] * x[i + V];
			}
			cost(P, h, w * (last ? 4500 : 740), B);
		}
		cost(P,j,(1-ref.turn)*K[last ? 11 : 12]*(1-.73*low),B);
	}
	return 1;
}

// Replay pending commands. The first command fills the queue.
static int replay(mjModel *m, mjData *d, Input sent, int issued, int lag, int width, Drives drives, double deadline) {
	if (issued)
		FOR (k, lag) {
			int n = issued - (lag - k + 3) / 4;
			mju_copy(d->ctrl, sent + 31 * (n < 0 ? 0 : n), 31);
			// No observed switch yet. Average motor force across its
			// possible arrival ticks at this pose, after saturation.
			if (k%4 < width && k/4+1 < issued) {
				Input pair = sent + 31*(k/4);
				double w = width == 4 ? (k+1.)/5 : 2./3;
				FOR (j,31) {
					double v = d->qvel[6+j], x = d->qpos[7+j] - VBIAS(j)*v/KP(j);
					double span = limit(drives,j,v)/KP(j);
					double a = lim(pair[j]-x,span), b = lim(pair[j+31]-x,span);
					if (a != b) d->ctrl[j] = x + mix(a,b,w);
				}
			}
			if (cpu() >= deadline) return 0;
			if (!tick(m, d, drives)) return -1;
		}
	return 1;
}

// Leave a joint-stop margin.
static void bound(Plant m, double *pose, int lean) {
	RANGE (j, 2, 31) {
		double scale = j >= 19 ? lean ? .44 : .48 : j >= 16 ? .455 : .46;
		pose[j + 7] -= stop(m, j, pose[j + 7], scale, 0);
	}
}

// Reserve grip for balance and keep later velocity targets reachable.
static double cruise(Input q, int z, int end, double a, Input u, double speed, double gain) {
	double near = 0, far = speed;
	for (int i = end; i + 5 <= z; i += end) {
		int j = mju_min(i + end, z);
		double t = DT * (j - i), radius = a * (.5 * DT * (i + j - end));
		double x = (q[Q * j] - q[Q * i]) / t, y = (q[Q * j + 1] - q[Q * i + 1]) / t;
		double along = (u[0] * x + u[1] * y) / speed, side = (u[0] * y - u[1] * x) / speed;
		if (fabs(side) >= radius) return 0;
		double span = sqrt(radius * radius - side * side);
		near = fmax(near, along - span);
		far = fmin(far, along + span);
	}
	return z >= end + 5 && near <= far ? fmax(0, far / speed - gain) : 0;
}

static int tip(Plant m, mjData *d, int b, double *pt) {
	int id = m->jnt_bodyid[9 + 7 * b];
	palm(m, b, d->xpos + 3 * id, d->xquat + 4 * id, pt);
	pt[2] += m->geom_size[3 * m->body_geomadr[id]];
	return id;
}

typedef struct {
	double pts[2][3], share, bias[31], impact, radius;
} Palms;

static __attribute__((noinline)) void project(Plant m, mjData *d, double target[][Q],
		Rates *vel, int len, int shift, double *K, Palms *p, int end) {
	double move[2];
	int t = mju_min(shift, len - 1);
	double *x = d->qpos, save[Q], a[4], z[3], line[3], J[3][V], G[3][V];
	double radius = p->radius = m->geom_size[3 * m->body_geomadr[m->jnt_bodyid[9]]];
	geometry(m, d);
	FOR (b, 2) tip(m, d, b, p->pts[b]);
	double gap = fmax(0, fmin(p->pts[0][2], p->pts[1][2]) - radius);
	double vz = fmin(0, d->qvel[2]);
	p->impact = (vz + sqrt(vz * vz + 19.62 * gap)) / 9.81;
	mju_copy(save, x, Q);
	FOR (i, len) {
		target[i][15] *= .69;
		target[i][22] *= .69;
	}
	mju_copy(x, target[t], Q);
	geometry(m, d);
	FOR (b, 2) tip(m, d, b, p->pts[b]);
	mju_sub3(line, p->pts[1], p->pts[0]);
	double width = mju_normalize3(line);
	mju_sub3(z, d->subtree_com + 3, p->pts[0]);
	double u = mju_dot3(z, line);
	p->share = mju_clip(u / fmax(.1, width), .35, .65);
	mju_addToScl3(z, line, -u);
	if (width < .1 || z[2] < .3) mju_copy3(z, (double[]){0,0,1});
	mju_normalize3(z);
	mju_quatZ2Vec(a, z);
	mju_negQuat(a, a);
	mju_mulQuat(x + 3, a, x + 3);
	double yaw = atan2(x[4], x[5]) - atan2(save[4], save[5]);
	yaw = .5 * atan2(sin(2 * yaw), cos(2 * yaw));
	yaw -= lim(yaw, .16);
	mju_mulQuat(a, (double[]){cos(yaw), 0, 0, sin(yaw)}, a);
	mju_mulQuat(x + 3, a, target[t] + 3);
	// Project gravity through the support map.
	mj_jacSubtreeCom(m, d, *G, 1);
	FOR (b, 2) {
		mj_jac(m, d, *J, NULL, p->pts[b], m->jnt_bodyid[9 + 7 * b]);
		mju_addToScl(*G, *J, b ? -p->share : p->share - 1, 3 * V);
		mju_subFrom3(p->pts[b], x);
		mju_rotVecQuat(p->pts[b], p->pts[b], a);
	}
	RANGE (j, 2, 31) {
		double tau = 0;
		FOR (k, 3) tau += z[k] * G[k][6 + j];
		p->bias[j] = lim(tau * 9.81 * MASS, .81 * CAP(j)) / KP(j);
	}
	x[2] = mju_clip(radius - .003 - p->pts[0][2], .55, .66);
	FOR (k, 2) {
		double dx = x[k] - save[k];
		move[k] = lim((target[end][k] - target[0][k]) / (DT * mju_max(1, end)) + .8 * lim(dx, .22), .3);
		x[k] = save[k] + lim(dx, .13);
	}
	FOR (i, len) {
		mju_addScl(target[i], x, move, DT * (i - t), 2);
		mju_copy(target[i] + 2, x + 2, 5);
		mju_copy(vel[i], move, 2);
		mju_zero(vel[i] + 2, 6);
		RANGE (j, 8, V) vel[i][j] = lim(vel[i][j], 3);
	}
	mju_copy(x, save, Q);
	mju_copy(K, (double[]){155,3300,320,62,160,56,.009,.012,1800,435,0,30000,630,1,0,.314,26}, 17);
	K[19] = 4; K[20] = .2; K[21] = 1.9; K[24] = .51;
	K[26] = 2800; K[28] = 980; K[29] = 33; K[30] = .0004; K[39] = .26;
}

// Freeze the rate projection during each sweep.
static void tilt_cost(row *P, Node *n, Node *map, Input q, Input v, double weight) {
	double R[9], e=up(n->q+3)-up(q+3);
	if (e>=0) return;
	mju_quat2Mat(R,n->q+3);
	row h={0};
	h[3]=-R[7];
	h[4]=R[6];
	// Tilt momentum divided by locked inertia.
	double A[9], axis[3]={R[5],-R[2],0}, local[3], rate[V];
	mju_quat2Mat(A,map->q+3);
	mju_mulMatTVec3(local,A,axis);
	FOR (i,V) rate[i]=axis[0]*map->L[0][i]+axis[1]*map->L[1][i];
	double scale=.12*mju_dot3(axis,axis)/fmax(.01,mju_dot3(local,rate+3));
	FOR (i,V) h[V+i]=scale*rate[i];
	FOR (i,V) e+=h[V+i]*(n->v[i]-v[i]);
	if (e<-.1) {
		h[B]=fmax(-.5,e+.1);
		cost(P,h,weight,B);
	}
}

int run(mjModel *m, mjData *d, Node *plan, double *out, Drives drives, double *sent, Input q, Input v, Input p,
		Input r, Input l, int lag, int issued, int len, double deadline) {
	// Only the support posture changes the forecast length.
	m->opt.iterations = 5;
	m->opt.ls_iterations = 8;
	m->opt.disableflags |= mjDSBL_ISLAND | mjDSBL_MIDPHASE;
	double target[51][Q];
	Quats rot[51];

	// Trunk 0, ankles 3/6, wrists 10/13. The extra node stores heading,
	// horizon, gait and contacts.
	double *mem = plan[H + 1].q;
	double dt = m->opt.timestep;
	// Save action two before overwriting the plan. Filter timeout gives lag -2.
	double backup[31] = {0};
	if (issued && mem[2] > 1) {
		FOR (a, U)
			backup[motor(a)] = plan[1].u[motor(a)] + lim(.6 * plan[1].F[a][B], .27);
	} else mju_copy(backup + 2, d->qpos + 9, U);
	if (issued && (lag == -2 || cpu() >= deadline)) goto timeout;
	int expired = !issued && (lag == -2 || cpu() >= deadline);
	Sole shoe = sole(m);
	// The estimator sets one coefficient for both feet.
	double mu = m->geom_friction[3 * m->body_geomadr[shoe.ankle[0]]];

	lag = issued < 2 || (issued < 5 && lag < 3) ? 1 : lag;
	int span = mju_min(len, 42), lean = 0;
	double slide = 0, peak = 0;
	int end = mju_min(13, len - 1);
	double duration = DT * mju_max(1, end), move[2];
	FOR (k, 2)
		move[k] = (q[end * Q + k] - q[k]) / duration;
	double pace0 = hypot(move[0], move[1]);
	if (!issued) mem[30] = len >= 19 && up(q + 3) < -.8;
	double height = 0;
	int flip = -1;
	FOR (i, len) {
		Input a = p + i * 42, w = v + i * V;
		double tilt = up(r + i * 56), h = fmin(a[11], a[20]), chest = a[2];
		if (mem[30] && i < 19 && (tilt > -.8 || h < 1 || fmax(a[32], a[41]) > .5))
			mem[30] = mem[2] = 0;
		double speed = hypot(w[0], w[1]);
		if (tilt < -.85 && h > .75 && fmin(a[32], a[41]) > .16 &&
			fabs(w[4]) > fmax(6, fabs(w[3]))) flip = i;
		// Little inward hip travel.
		Input t = q + i * Q;
		lean += i < 20 && chest > .42 && tilt < .84 && t[4] * t[6] - t[3] * t[5] > .125 &&
			   fmin(t[29], t[35]) < .32 && fmin(t[27] - m->jnt_range[42], m->jnt_range[55] - t[33]) < .14;
		// Brake on slip.
		if (i < span) {
			Input feet = l + i * 42;
			slide += fmin(speed, fmin(mju_norm3(feet + 9), mju_norm3(feet + 18)));
		}
		if (i >= end) {
			Input u = t - end * Q;
			peak = fmax(peak, hypot(t[0] - u[0], t[1] - u[1]) / duration);
		}
		height = fmax(height, h);
		// Upright peak with raised feet.
		if (i >= 14 && i + 1 < len && (!mem[7] || mem[7] < issued - 18) && tilt > .66 && chest > 1.19 &&
			chest >= a[2 - 42] && chest > a[2 + 42] && h > chest - .9 && speed < 2.85) {
			mem[7] = issued + i;
			mem[6] = atan2(q[6], q[3]);
		}
		if (tilt < -.5 && fmax(a[11], a[20]) > .98) {
			if (fmin(a[32], a[41]) < .105) mem[19] = issued + 24;
			if (fmin(a[32], a[41]) < .32)
				FOR (k, 2) {
					double z[3];
					palm(m, k, a + 30 + 9 * k, r + 56 * i + 40 + 12 * k, z);
					if (z[2] < .13) mem[19] = issued + 24;
				}
		}
	}
	int hands = mem[30], wheel = hands ? 2 : mem[19] > issued;
	if (2 * lean > mju_min(len, 20)) mem[5] = issued + 36;
	lean = !wheel && mem[5] > issued;
	int lift = flip;
	while (lift > 0 && fmin(p[42*lift+11], p[42*lift+20]) > .15) lift--;
	int shift = (lag + 2) / 4;
	double delay = sat((lag - 2) * .25);
	// Sprint mode: reject infeasible acceleration, lower overflying feet
	Rates vel[51];
	Points body[51];
	// Fade fast gains within 400 ms.
	double *mode = mem + 18;
	double fast = fmax((peak - 1.65) / 0.85, (height - 0.185) / .14);
	*mode = wheel ? 0 : sat(fmax(fast, *mode - .05));
	double low = lean ? 0 : sat((.77 - q[2]) / .21);
	*mode *= 1. - low;
	int gait = !wheel;
	double standing = gait * (1 - low);
	double air = standing * sat((height - .15) / .10);
	int upright = gait && low < .1;
	double K[41], calm = sat((1.28 - peak) / .6);
	FOR (j, 41) {
		double a = walk[j] * (j < 38 ? 1 : calm);
		K[j] = mix(a, race[j], *mode) * (j < 38 ? 1 : 1 - low);
	}
	K[39] += .036 + .075 * *mode;

	// Low-grip changes in percent.
	if (upright) {
		double weight = sat((.76 - mu) / .32);
		const signed char change[] = {
			0, -19, 30, 38, 11, 11, 52, 52, 10, -45,
			-45, 10, -37, 17, -13, 0, 7, -19, -17, 71,
			71, 6, 4, 4, -21, 0, -10, 0, 13, 18,
			0, 5, 0, 3, 0, 0, 0, -22, 0, 14,
			0
		};
		FOR (j, 41) K[j] *= 1 + .01 * weight * change[j];
		// For long queues adjust both gait tables.
		const signed char tuning[] = {
			0, 5, -12, 47, 41, 41, 47, 47, -8, -46,
			-46, -11, -24, 3, 5, -5, 10, -3, -7, 39,
			39, 29, 19, 19, -6, 0, -31, 0, -24, 3,
			0, 6, 0, 12, 0, 0, 0, 12, 0, 2,
			0
		};
		if (!lean && issued>=3) FOR (j,41) K[j] *= 1 + .01*delay*tuning[j];
	}
	double run = sat((pace0 - K[35]) / K[36]);
	if (wheel || peak < 1.50) run = 0;
	if (!issued) {
		mem[23] = pace0 > 1.4 && slide > .65 * span;
		if (gait && q[2] > .75) {
			mem[24] = hypot(v[0], v[1]) < .22 && peak < .3;
			if (len > 1) mem[4] = sat((hypot(v[0] - move[0], v[1] - move[1]) - .25) * 5);
		}
	}
	mem[22] = gait ? sat(fmax(mem[22] - .02, (slide / span - .35) / .34)) : 0;
	if (mem[23]) mem[22] *= sat((issued - 28) / 32.);
	// Finish the one-time startup tests even at an opening cutoff.
	if (expired) goto timeout;
	double brake = mem[22] * (1 - low) * (.5 + .5 * sat((.74 - mu) * 4));
	// Start low on both feet if nearly still.
	if (mem[24] && gait) brake = fmax(brake, sat((28 - issued) / 12.));
	// Use half a stance of impulse.
	double slip = standing * sat((.54 - mu) * 5) * sat((issued - 10) * .1);
	int left = mem[7] - issued;
	int leap = gait && mem[7] && left <= 39 && left >= -24 && p[2] > .75 && len > 1;
	double spanxy[3], follow=0;
	if (lean) {
		follow=sat((issued-8)/26.);
		geometry(m, d);
		mju_sub3(spanxy, d->xpos + 3 * shoe.ankle[0], d->xpos + 3 * shoe.ankle[1]);
		// Slow leg reversals and early drift feedback.
		leap = run = slip = brake = air = 0;
		K[39] = .32;
		K[24] = .29;
		K[25] = .95;
		K[17] = .062 + .033 * follow;
		K[13] = K[14] = 1;
		K[9] *= .55;
	}
	int stride = upright && !leap && !lean;
	// Store clearance. Blend for three calls.
	if (left == 14) {
		double z = 0;
		FOR (i, len) if (abs(i - left) <= 7)
			z = fmax(z, fmin(p[42 * i + 11], p[42 * i + 20]));
		mem[8] = .70 * sat(3 * (z - .42));
	}
	Ref view[H + 1];

	// Bound support drift and regularize stance.
	{
		double load = leap ? 1 : brake, active = fmax(run,load);
		int z = len - 1;
		double pace = leap ? 0 : sat((pace0 - .45) * 1.8) * sat((issued - 26) * .06);
		// Use COM speed during loading, trunk otherwise.
		int push = z && fmax(slip,active)>.001 && !leap;
		if (push) momentum(m, d);
		Input current = push ? d->subtree_linvel + 3 : d->qvel;
		if (run && pace && standing && pace0 > 0) {
			double room = cruise(q, z, end, .62 * mu * 9.81, move, pace0, K[31]);
			double going = sat(mju_dot(current, move, 2) / (pace0 * pace0) + .05);
			K[31] += run * pace * standing * going * room;
		}
		double pull[2];
		FOR (k, 2)
			pull[k] = mix(K[31] * move[k], pace * lim(.84 * move[k], 1.35), brake) +
					  .32 * lim(1.4 * (q[k] - d->qpos[k]), 1) - current[k];
		double demand = mju_norm(pull, 2), budget = .13 * 9.81 * mu;
		slip *= sat((demand - .4 * budget) * 4);
		double weight = lean ? 1 : fmax(slip,active);
		int edit = z && weight > .001;
		// Invert the longer leg's requested span. Spread the bend in time.
		double fold[51]={0}, rate=.4*DT*drives[1][22];
		if (edit && stride && (height>.28 || mem[32]>0)) {
			double next=0;
			for (int i=z;i>=0;i--) {
				Input a=p+42*i;
				double h=fmin(a[11],a[20]), w=sat(4*(h-.28))*sat(5*(up(r+56*i)-.65));
				w*=sat(hypot(v[V*i],v[V*i+1])-1.7)*sat(8*(a[2]-1));
				double b=fmin(1.53,2*acos(sat((a[2]-h-.26)/.68))-.51);
				fold[i]=next=fmax(next-rate,w*fmax(0,b));
			}
			next=mem[32];
			FOR(i,len) fold[i]=next=fmax(next-rate,fold[i]);
		}
		mem[32]=fold[0];
		volatile double drop = run * K[33];
		double fraction = budget / fmax(budget, demand);
		FOR (k, 2)
			move[k] = lean ? lim(.76 * move[k] + follow * lim(q[k] - d->qpos[k], .3), .85)
							 : leap ? lim(.72 * current[k], 1.2)
							 : current[k] + mix(lim(pull[k], K[32]), fraction * pull[k], slip);
		mju_copy(*target, q, len*Q);
		mju_copy(**rot, r, len*56);
		mju_copy(**body, p, len*42);
		FOR (i, len) {
			double *x = target[i];
			bound(m, x, lean);
			if (!edit) continue;
			double reach = .94, knee = .67+fold[i], toe = .42*fold[i], lift = 0, tuck = 0, load_leg = .7 * brake;
			if (leap) {
				double t = DT * abs(i - left), u = t - .26, h = sat(1 - u / .125), rise = sat((u - .125) / .19);
				reach = .791 + .18 * h * h + .15 * rise;
				lift = 4.905 * fmax(0, .26 * .26 - t * t) + .05 * h;
				knee = 1.62 - 1.26 * h - .9 * rise + .35 * sat(-u / .105);
				toe = .51 * sat(1 - fabs(u) / .092);
				// A zero-slope pulse entirely inside the 520 ms flight.
				tuck = sat(1 - 25 * t * t);
				tuck *= tuck * mem[8] * sat((14.-left) / 3);
				load_leg = 1;
				mju_zero(x + 3, 4);
				mju_zero(x + 23, 3);
				x[3] = cos(mem[6]);
				x[6] = sin(mem[6]);
				x[9] = x[16] = .65 - 1.95 * sat((.42 - t) / .178) + 1.35 * sat((.215 - t) / .17);
			}
			// Load and land symmetrically.
			double R[9], leg[6] = {-.47 * knee, 0, 0, knee, mju_clip(toe - .53 * knee, m->jnt_range[48] + .02, m->jnt_range[49] - .02)};
			// Tuck with spare ankle travel and low pitch impulse.
			leg[0] -= .30 * tuck;
			leg[3] += tuck;
			leg[4] -= .31 * tuck;
			FOR (k, 12)
				x[26 + k] += load_leg * (leg[k % 6] - x[26 + k]);
			double rise = reach + lift - x[2];
			x[2] += lean ? (.2 - .12 * follow) * (.82 - x[2]) : load_leg * (leap ? rise : lim(rise, .08));
			FOR (k, 2) {
				double du = weight * ((leap ? d->qpos : q)[k] + DT * i * move[k] - x[k]);
				x[k] += du;
				FOR (b, 14)
					body[i][b][k] += du;
				x[k + 4] *= lean ? .86 + .09 * follow : 1 - .48 * brake;
			}
			mju_normalize4(x + 3);
			if (lean) mju_copy4(rot[i][0], x + 3);
			mju_quat2Mat(R, x + 3);
			if (fold[i]) lift=.68*(cos(.255)-cos(.255+.5*fold[i]))+
				sat(fold[i])*.17*sat((x[2]-.95)*5);
			double split[3];
			mju_sub3(split, body[i][3], body[i][6]);
			if (lean) {
				double share = sat((.05 - mju_dot(split, spanxy, 2)) / .06);
				FOR (k, 2) {
					double center = x[k] + d->subtree_com[3 + k] - d->qpos[k] - .5 * (body[i][3][k] + body[i][6][k]);
					double side = .34 * share * lim(spanxy[k] - split[k], .32);
					body[i][3][k] += .62 * lim(center, .2) + side;
					body[i][6][k] += .62 * lim(center, .2) - side;
				}
			}
			FOR (b, 2) {
				int id = 3 + 3 * b, side = 1 - 2 * b;
				double *foot = body[i][id];
				FOR (k, 2) {
					double width = (leap ? .128 : .12) * R[3 * k + 1];
					width += lim(.29 * pace * (split[k] - 2 * width), .18);
					foot[k] += load * (x[k] + side * width + (.043 - .12 * tuck) * R[3 * k] - foot[k]);
				}
				foot[2] -= drop;
				foot[2] += load * (shoe.depth + lift + .14 * tuck + .09 * pace * sat(4 * side * split[2]) - foot[2]);
				if (leap) mju_copy4(rot[i][id], x + 3);
				if (lean) {
					double *t = rot[i][id], h = shoe.depth;
					foot[2] = h + .4 * fmax(0, foot[2] - h - .03);
					t[1] *= .45;
					t[2] *= .45;
					mju_normalize4(t);
				}
			}
			mju_copy3(body[i][0], x);
		}
		if (edit)
			FOR (i, len) {
				// Skip unused velocity rows.
				if (i > H + shift && i + 1 < len) continue;
				int low = i ? i - 1 : 0, high = mju_min(i + 1, len - 1);
				mj_differentiatePos(m, vel[i], DT * (high - low), target[low], target[high]);
				if (lean) FOR (k, V) vel[i][k] = lim(vel[i][k], k < 3 ? .85 : k < 22 ? 3 + 2 * follow : 3);
				if (leap) vel[i][15]=vel[i][8];
			}
		else
			mju_copy(*vel, v, V * len);
	}
	// Tie midpoints at the first two unobserved switch boundaries.
	int width = issued == 2 && lag == 6 ? 4 : issued == 3 && lag == 8;
	int status = replay(m, d, sent, issued, lag, width, drives, deadline);
	if (!status) goto timeout;
	if (status < 0) goto failed;

	Palms h;
	if (hands) {
		project(m, d, target, vel, len, shift, K, &h, end);
		K[22] = K[23] = .1 + .25 * sat(issued / 8.);
	}
	double carry[2] = {0}, drift[2] = {0}, response[2] = {0};
	_Static_assert((H + 2) * sizeof(Node) <= (700u << 10), "preview storage");
	Support support_at[51];
	support(body, rot, vel, air, support_at, len, shoe);
	// Build goals only as far as the rollout reaches.
	double risk = 0;
	// Allow a small grip margin near slip.
	double grip = mix(K[27], mu, K[38]);
	if (upright) grip = fmin(grip, 1.075 * mu);
	// Look through a change of support to or from a low pose.
	int sub = 4, steps = 16;
	FOR (i, mju_min(len, H + 1))
		if (wheel || q[i * Q + 2] < .77 || up(q + i * Q + 3) < .5)
			steps = H;

	int warm = issued ? mem[2] - 1 : 0;
	double relax = 0;
	// Warm the first three plans with a short sweep.
	int seed = issued < 3 && upright;
	int repeat = 0;
	if (seed) steps = 6 - issued;
	do {
		FOR (i, steps + 1) {
			Node *n = plan + i;
			int step = i + shift, t = mju_min(step, len - 1);
			Ref goal = {.q = target[t], .v = vel[t], .p = body[t], .r = rot[t], .gait = gait,
				.limb = hands ? 415 : 0, .brake = !lean && upright ? delay : 0};
			if (wheel == 1) transfer(m, &goal, shoe);
			if (hands) goal.gain = 1;
			else if (wheel && goal.p[0][2] < .78) {
				goal.low = .5;
				mju_copy(goal.drift, drift, 2);
			} else {
				double floor = goal.low = lean ? 0 : low_support(goal.p);
				if (floor < 1 && t < len - 1) {
					Support a = support_at[t];
					// Signed by stance side. Fade out through a support exchange.
					if (stride && issued >= 3 && floor < .1)
						goal.spin = (a.weight[0] - a.weight[1]) * delay * sat((mju_norm3(goal.v + 3) - .8) * .65);
					goal.gamma = a.gamma;
					// Keep intended angular impulse while preparing a free pitch rotation.
					if (flip >= 0 && gait && !lean && !leap) {
						goal.tumble = sat(1 + .1 * (t - lift)) * sat(.125 * (flip - t));
						goal.limb = 415 * sat(1 + .1 * (t - lift));
					}
					goal.gain = K[14] * (1 - floor) * (1 - K[34] * run);
					FOR (k, 2) {
						goal.icp[k] = a.point[k] + carry[k];
						double plant = sat((.16 - goal.p[3 + 3 * k][2]) * 9);
						goal.locked[k] = mix(a.locked[k], plant, .32 * run);
						if (lean) {
							// Balance between ankles.
							goal.locked[k] = .5;
							goal.icp[k] = .5 * (goal.p[3][k] + goal.p[6][k]) + .12 * follow * move[k];
						}
					}
				}
				FOR (k, 2) {
					goal.drift[k] = drift[k] - response[k] * floor;
					// Extend pose and support.
					if (step >= len) {
						goal.drift[k] += .5 * DT * (step - t) * (vel[t][k] + vel[len / 2][k]);
						if (t) goal.locked[k] = .65 * support_at[t - 1].weight[k];
					}
				}
			}
			if (!i) {
				// Slow support motion tolerates a coarser step.
				sub = goal.low > .35 ? 2 : 4;
				relax = .68 + .18 * goal.low;
				m->opt.timestep = DT / sub;
			}
			goal.prev = i ? n[-1].u : issued ? sent + 31 * (issued - 1) : NULL;
			Node *prev = i < warm ? (repeat ? n : n + 1) : NULL;
			row x = {0};
			if (prev) error(m, x, prev->q, prev->v, d->qpos, d->qvel);
			mju_copy(n->q, d->qpos, Q);
			mju_copy(n->v, d->qvel, V);
			Input pose = goal.q;
			double cmd[Q];
			if (hands) {
				mju_addScl(cmd + 9, pose + 9, h.bias + 2, sat((.095 + DT * i - h.impact) / .075), U);
				pose = cmd;
			}
			FOR (a, U) {
				int j = motor(a);
				double u0 = pose[7 + j] - VBIAS(j) / KP(j) * goal.v[6 + j];
				n->desired[a] = u0;
				if (!prev) n->u[j] = u0;
				else {
					float z = relax * prev->F[a][B];
					FOR (k, B)
						z += x[k] * prev->F[a][k];
					double max = j >= 19 ? K[25] : j == 18 ? .9 : j >= 16 ? .58 : wheel ? 1.71 : .72;
					n->u[j] = u0 + lim(prev->u[j] - u0 + lim(z, K[24]), max);
				}
			}
			if (cpu() >= deadline) goto timeout;
			int exact = i < 2;
			if (i < steps && !advance(m, d, n, K, exact, wheel, grip, i % 5 == 0 || goal.turn || goal.spin, drives, shoe,
			    stride && flip<0 && goal.low<.1 && n->q[2]>=.8 && up(goal.r[0])>.5)) {
				if (exact) goto failed;
				steps = i;
			}
			if (i == steps) {
				geometry(m, d);
				mj_jacSubtreeCom(m, d, *n->J, 1);
				mj_angmomMat(m, d, *n->L, 1);
			}
			// Reuse maps at command arrival.
			if (!i)
				FOR (k, 2) {
					double dx = n->q[k] - goal.q[k], speed = 0;
					FOR (j, V)
						speed += (n->J[k][j] + (1 - 2 * k) * n->L[1 - k][j] / K[16]) * (n->v[j] - goal.v[j]);
					// Filter lag over one step.
					double *avg = mem + 9 + k;
					if (stride && !air) {
						if (!repeat) *avg += .058 * (lim(dx, .42) - *avg);
						carry[k] = -.19 * delay * (*avg) * (1 - slip);
					} else * avg = 0;
					double reach = lim(dx, K[17]), kick = K[18] * speed - reach;
					response[k] = kick + lim(dx, gait ? .22 : .15);
					drift[k] = dx + kick + .72 * slip * reach +
							   mem[4] * sat((24 - issued) / 12.) * (reach + lim(.18 * speed, .18));
				}
			if (i) {
				// Compute body and ankle maps once per stage.
				int markers=goal.low || goal.limb;
				double align[4], inv[4];
				if (markers) {
					mju_negQuat(inv, goal.r[0]);
					mju_mulQuat(align, d->xquat + 4, inv);
				}
				const int slot[] = {3, 6, 2, 5, 8, 9, 10, 11, 12, 13};
				const int joint[] = {25, 31, 23, 29, 4, 6, 9, 11, 13, 16};
				FOR (b, markers ? 10 : 2) {
					int id = m->jnt_bodyid[joint[b]], a = slot[b];
					Input point = d->xpos + 3 * id;
					double j[6][V], e[6], ang[3];
					mj_jacBody(m, d, *j, b < 2 ? j[3] : NULL, id);
					if (b < 2) {
						mju_sub3(e, point, goal.p[a]);
						mju_subFrom(e, goal.drift, 2);
						mju_subQuat(ang, d->xquat + 4 * id, goal.r[a]);
						mju_mulMatVec3(e + 3, d->xmat + 9 * id, ang);
						FOR (k,6) marker(n->feet[b][k],j[k],0,e[k]);
					}
					if (markers) {
						// Shape is relative to the original trunk, before foot edits.
						Input shape = p + 42*t;
						if (goal.limb && gait) mju_sub3(ang, shape + 3*a, shape);
						else mju_sub3(ang, goal.p[a], goal.p[0]);
						mju_rotVecQuat(e, ang, align);
						FOR (k,3) marker(n->marker[b][k],j[k],6,point[k]-d->xpos[3+k]-e[k]);
					}
				}
				if (hands) FOR (b, 2) {
					double pt[3], J[3][V];
					int id = tip(m, d, b, pt);
					mj_jac(m, d, *J, NULL, pt, id);
					double w = goal.locked[b] = b ? h.share : 1 - h.share;
					FOR (k, 3) {
						double t = k < 2 ? h.pts[b][k] + goal.q[k] : h.radius - .003;
						if (k < 2) goal.icp[k] += w * t;
						marker(n->feet[b][k],J[k],0,pt[k]-t);
					}
				}
			}
			// Transport preview gravity through the predicted pelvis.
			if (i && stride && goal.low < .1) {
				double inv[4], gravity[3];
				mju_negQuat(inv, goal.r[7]);
				mju_rotVecQuat(gravity, (double[]){0, 0, 1}, inv);
				mju_mulMatVec3(goal.pelvis, d->xmat + 9 * m->jnt_bodyid[19], gravity);
			}
			if (goal.turn) mju_copy3(goal.com, d->subtree_com + 3);
			if (goal.spin)
				FOR (k, 2) goal.pivot[k] = d->subtree_com[3 + k] - d->xpos[3 * shoe.ankle[goal.spin < 0] + k];
			mju_subFrom(goal.icp, d->subtree_com + 3, 2);
			// Limit targets on signs of falling.
			if (i == 5 && gait && view[0].low < .15) {
				double tilt = fabs(d->xmat[17] - up(goal.r[0])), drop = goal.p[0][2] - d->xpos[5];
				risk = sat((fmax(3.2 * tilt, 10 * drop) - .34) * 2.6) * sat((mem[25] - .075) * 16);
			}
			view[i] = goal;
			if (exact)
				FOR (k, sub - 1) {
					if (cpu() >= deadline) goto timeout;
					if (!tick(m, d, drives)) goto failed;
				}
		}
		K[24] *= 1 - .58 * risk;
		K[39] = fma(.4, risk, K[39]);
		mem[2] = steps;
		_Alignas(64) row P[N];
		for (int i = steps; i >= 0; i--) {
			int map_stage = (i + 2) / 5 * 5;
			if (map_stage > steps || i == steps) map_stage = steps;
			if (cpu() >= deadline) goto timeout;
			if (!i) FOR (j,12) plan[H+1].u[j]=plan->F[25+j][X+j];
			if (!backward(m, plan + i, plan + map_stage, view[i], P, i == steps, i, K, drives)) goto failed;
			if (i && stride && flip<0 &&
			    view[i].low<.1 && i+shift<len)
				tilt_cost(P,plan+i,plan+map_stage,q+(i+shift)*Q,v+(i+shift)*V,K[2]*(1-delay));
		}
		if (!seed) break;
		seed = 0;
		repeat = 1;
		warm = steps;
		steps = 12 + 2 * issued;
		mju_copy(d->qpos, plan->q, Q);
		mju_copy(d->qvel, plan->v, V);
		K[24] /= 1 - .58 * risk;
		K[39] -= .4 * risk;
		risk = 0;
	} while (1);
	if (cpu() >= deadline) goto timeout;
	m->opt.timestep = dt;
	out[0] = out[1] = 0;
	FOR (a, U) {
		int j = motor(a);
		double u = plan->u[j] + lim(relax * plan->F[a][B], K[24]);
		if (issued) {
			double old = view[0].prev[j];
			// On broad support, center the command between the adjacent targets.
			double du = lim(old - u, .5);
			double next = plan[1].u[j] + (steps > 1 ? lim(relax * plan[1].F[a][B], K[24]) : 0);
			double rho = (j >= 19 ? K[22] : K[23]) + .10 * view[0].low + .25 * brake;
			double w = gait ? sat((view[0].low - .1) * 1.25) : 0;
			u += rho * du + w * ((.29 - rho) * du + .31 * lim(next - u, .5));
		}
		// Brake before a projected joint stop at command arrival.
		double v0 = plan->v[j + 6], v1 = plan[1].v[j + 6], speed = .7 * v0 + .3 * v1;
		double z = mix(plan->q[j + 7] + .023 * v0, plan[1].q[j + 7] + .012 * v1, .36);
		u -= lim(5 * stop(m, j, z, .5, .019), .37);
		u -= .04 * lim(excess(speed, j, .85, drives), 5);
		out[j] = u;
	}
	double du[U];
	mju_sub(du, out + 2, plan->u + 2, U);
	mem[25] = gait ? .68 * mem[25] + .32 * mju_norm(du, U) / sqrt(U) : 0;
	return -1;
timeout:
	m->opt.timestep = dt;
	mem[2] = 0;
	mju_copy(out, backup, 31);
	return -2;
failed:
	m->opt.timestep = dt;
	return -89;
}

// Hold the measured pose on numerical rejection.
__attribute__((optimize("no-fast-math")))
int command(void **x, double *sent, Input q, Input v, Input p, Input r, Input l,
            double *out, int lag, int n, int len, double deadline) {
	int code=run(x[2],x[3],x[4],out,x[6],sent,q,v,p,r,l,lag,n,len,deadline);
	int stopped=code==-2;
	mjData *d=x[1], *b=x[3];
	int bad=code < -88;
	FOR (i,mjNWARNING) bad|=b->warning[i].number!=0;
	FOR (i,31) bad|=!(fabs(out[i])<=100);
	if (bad) {
		code=-89;
		mj_resetData(x[2],b);
		out[0]=out[1]=0;
		mju_copy(out+2,d->qpos+9,U);
	}
	if (code < -88) memset(x[4],0,(H+2)*sizeof(Node));
	return stopped;
}
