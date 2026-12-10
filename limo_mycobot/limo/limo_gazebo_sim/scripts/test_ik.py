import math
import PyKDL
import numpy as np

def build_mycobot_chain(tcp_z_offset: float = 0.082) -> PyKDL.Chain:
    chain = PyKDL.Chain()
    R = PyKDL.Rotation.RPY
    chain.addSegment(PyKDL.Segment("base_footprint_to_j1", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, 1.57079633), PyKDL.Vector(0, 0, 0.15))))
    chain.addSegment(PyKDL.Segment("o1", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, 0), PyKDL.Vector(0, 0, 0.13156))))
    chain.addSegment(PyKDL.Segment("s1", PyKDL.Joint("j1", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o2", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 1.5708, -1.5708), PyKDL.Vector(0, 0, 0))))
    chain.addSegment(PyKDL.Segment("s2", PyKDL.Joint("j2", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o3", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, 0), PyKDL.Vector(-0.1104, 0, 0))))
    chain.addSegment(PyKDL.Segment("s3", PyKDL.Joint("j3", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o4", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, -1.5708), PyKDL.Vector(-0.096, 0, 0.06462))))
    chain.addSegment(PyKDL.Segment("s4", PyKDL.Joint("j4", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o5", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(1.5708, -1.5708, 0), PyKDL.Vector(0, -0.07318, 0))))
    chain.addSegment(PyKDL.Segment("s5", PyKDL.Joint("j5", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o6", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(-1.5708, 0, 0), PyKDL.Vector(0, 0.0456, 0))))
    chain.addSegment(PyKDL.Segment("s6", PyKDL.Joint("j6", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("tcp", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(PyKDL.Rotation.Identity(),
                    PyKDL.Vector(0, 0, tcp_z_offset))))
    return chain

chain = build_mycobot_chain(0.095)
fk = PyKDL.ChainFkSolverPos_recursive(chain)
jac_solver = PyKDL.ChainJntToJacSolver(chain)
JOINT_LIMITS = [(-2.88,  2.88)]*5 + [(-3.05, 3.05)]

def compute_side_grasp_frame(grasp_pos_arm, approach_angle, current_rot=None):
    ca = math.cos(approach_angle)
    sa = math.sin(approach_angle)
    Zx, Zy, Zz = ca, sa, 0.0
    Xx1, Xy1, Xz1 = -sa, ca, 0.0
    Yx1, Yy1, Yz1 = 0.0, 0.0, 1.0
    rot1 = PyKDL.Rotation(Xx1, Yx1, Zx,  Xy1, Yy1, Zy,  Xz1, Yz1, Zz)
    Xx2, Xy2, Xz2 =  sa, -ca, 0.0
    Yx2, Yy2, Yz2 =  0.0, 0.0, -1.0
    rot2 = PyKDL.Rotation(Xx2, Yx2, Zx,  Xy2, Yy2, Zy,  Xz2, Yz2, Zz)
    best_rot = rot1
    if current_rot is not None:
        err1 = abs((rot1 * current_rot.Inverse()).GetRotAngle()[0])
        err2 = abs((rot2 * current_rot.Inverse()).GetRotAngle()[0])
        if err2 < err1:
            best_rot = rot2
    pos = PyKDL.Vector(grasp_pos_arm[0], grasp_pos_arm[1], grasp_pos_arm[2])
    return PyKDL.Frame(best_rot, pos)

def solve_pos_only(target_pos, q_seed, max_iter=300):
    q = PyKDL.JntArray(6)
    for i in range(6):
        q[i] = float(q_seed[i])
    lam = 0.02

    for it in range(max_iter):
        f = PyKDL.Frame()
        fk.JntToCart(q, f)
        dp = np.array([target_pos[i] - f.p[i] for i in range(3)])
        e_pos = np.linalg.norm(dp)
        if e_pos < 1e-3:
            return [q[i] for i in range(6)], e_pos

        jac = PyKDL.Jacobian(6)
        jac_solver.JntToJac(q, jac)
        J3 = np.zeros((3, 6))
        for r in range(3):
            for c in range(6):
                J3[r, c] = jac[r, c]

        JJT = J3 @ J3.T + (lam**2) * np.eye(3)
        dq  = J3.T @ np.linalg.solve(JJT, dp)
        md  = np.max(np.abs(dq))
        if md > 0.2:
            dq *= 0.2 / md
        for i in range(6):
            q[i] = float(np.clip(q[i] + dq[i], JOINT_LIMITS[i][0], JOINT_LIMITS[i][1]))

    f = PyKDL.Frame()
    fk.JntToCart(q, f)
    e_f = np.linalg.norm([target_pos[i] - f.p[i] for i in range(3)])
    if e_f < 0.005:
        return [q[i] for i in range(6)], e_f
    return None, e_f

def solve(target_frame: PyKDL.Frame, q_seed, w_pos=1.0, w_rot=0.3):
    q   = PyKDL.JntArray(6)
    for i in range(6):
        q[i] = float(q_seed[i])
    lam = 0.02
    W   = np.diag([w_pos]*3 + [w_rot]*3)

    for _ in range(800):
        f = PyKDL.Frame()
        fk.JntToCart(q, f)
        dp = np.array([target_frame.p[i] - f.p[i] for i in range(3)])
        Rd = target_frame.M * f.M.Inverse()
        angle = Rd.GetRotAngle()
        rot_angle = angle[0]
        rot_axis  = angle[1]
        dr = np.array([rot_axis[i] * rot_angle for i in range(3)])
        
        # Relax yaw rotation around the vertical Z-axis of the base footprint
        dr[2] = 0.0
        
        e_pos = np.linalg.norm(dp)
        e_rot = np.linalg.norm(dr) # calculate norm of the constrained axes
        if e_pos < 1e-3 and e_rot < 0.1:
            return [q[i] for i in range(6)], e_pos, e_rot

        e = np.concatenate([dp, dr])
        jac = PyKDL.Jacobian(6)
        jac_solver.JntToJac(q, jac)
        J = np.zeros((6, 6))
        for r in range(6):
            for c in range(6):
                J[r, c] = jac[r, c]

        Jw = W @ J
        ew = W @ e
        JJT    = Jw @ Jw.T + (lam**2) * np.eye(6)
        J_pinv = Jw.T @ np.linalg.solve(JJT, np.eye(6))
        dq_primary = J_pinv @ ew

        q_ref = np.array([0.0]*6)
        k_null = 0.5
        dq_null_desired = k_null * (q_ref - np.array([q[i] for i in range(6)]))
        N  = np.eye(6) - J_pinv @ Jw
        dq = dq_primary + N @ dq_null_desired

        md = np.max(np.abs(dq))
        if md > 0.15:
            dq *= 0.15 / md
        for i in range(6):
            q[i] = float(np.clip(q[i] + dq[i], JOINT_LIMITS[i][0], JOINT_LIMITS[i][1]))

    f = PyKDL.Frame()
    fk.JntToCart(q, f)
    dp_f = np.array([target_frame.p[i] - f.p[i] for i in range(3)])
    Rd_f = target_frame.M * f.M.Inverse()
    a_f  = Rd_f.GetRotAngle()
    e_pos_f = np.linalg.norm(dp_f)
    e_rot_f = abs(a_f[0])
    if e_pos_f < 0.01:
        return [q[i] for i in range(6)], e_pos_f, e_rot_f
    return None, e_pos_f, e_rot_f

# Setup parameters
seed = [-1.57079633, 0.0, 0.0, 0.0, 0.0, 0.0]
lx, ly, lz = 0.233, 0.0, 0.40
approach_angle = 0.0

# Standoff target
pre_x = lx - math.cos(approach_angle) * 0.06
pre_y = ly - math.sin(approach_angle) * 0.06
pre_pos = (pre_x, pre_y, lz)

target_frame = compute_side_grasp_frame(pre_pos, approach_angle)
target_pos = [pre_pos[i] for i in range(3)]

pos_sol, pos_err = solve_pos_only(target_pos, seed)
print(f"solve_pos_only: sol={pos_sol}, err={pos_err}")

if pos_sol is not None:
    sol, e_pos, e_rot = solve(target_frame, pos_sol, w_pos=1.0, w_rot=0.5)
    print(f"solve: sol={sol}, e_pos={e_pos}, e_rot={e_rot}")
    if sol is not None:
        f = PyKDL.Frame()
        fk.JntToCart(PyKDL.JntArray(6), f) # wait, print for the solution
        q_sol = PyKDL.JntArray(6)
        for i in range(6): q_sol[i] = sol[i]
        fk.JntToCart(q_sol, f)
        print(f"Solution EE position: ({f.p[0]:.4f}, {f.p[1]:.4f}, {f.p[2]:.4f})")
        print(f"Solution EE orientation (RPY): {f.M.GetRPY()}")
else:
    print("pos_sol is None!")
