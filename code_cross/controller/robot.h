// Shared by plan.c and estimator.c. Compile with -DV=<degrees of freedom> -DU=<driven joints>.
#define NJ (V - 6)
// Everything that differs between robots beyond the MuJoCo model. controller.py fills it
// from the model and the list of tracked bodies; no entry is tuned by hand.
enum { LEG, WAIST_YAW, WAIST, ARM, PASSIVE };
typedef struct {
	int legs;                  // leg controls, first in the optimizer's order
	int brake_limited;         // the torque-speed curve also bounds braking
	int torso, pelvis;         // bodies carrying the shoulders and the hips
	int ps, ts;                // their slots among the tracked bodies, 0 or 7
	int foot[2], track[14];    // body ids
	int motor[NJ], column[NJ]; // control column to actuator and back, -1 if not driven
	int kind[NJ];
	int hip[2], knee[2], ankle[2], shoulder[2]; // actuators of the sagittal joints, -1 if absent
	int sole, imu;             // a geom of the left sole, carrying the feet's friction; the site of the IMU
	int bias[NJ];              // encoder offset mode of each joint, 0 for none
	double sign_hip[2], sign_knee[2], sign_ankle[2], sign_shoulder[2]; // +1 if a positive angle turns about +y
	double effort[NJ], speed[NJ], taper[NJ]; // torque limit, top speed, stall torque over limit
	double x0, x1, hw, depth, cx; // sole contact points in the ankle frame: rear, front, half width, ankle height; support centre
	double heel, toe, edge;       // ends and outer edge of the sole's outline
	double len, mass;          // leg length and total mass relative to the X2
	double tau, w2, mh;        // sqrt(h/g), g/h and m h of the centre of mass at stance
	double width, thigh;       // half stance width, share of knee flexion taken by the hip
	double hip_z, chest_z;     // standing heights of the hip pair and of the torso body
	double base_z, hip_x;      // standing height of the floating base, the hips' offset ahead of it
} Robot;
typedef const Robot *Body;
