"""One instrumented trial: where does the in-box hold stall?"""
import math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_dodeca_sim as E
from eval_smolvla_so101 import load_policy, build_batch, predict, rad_to_ticks, ticks_to_rad, MAX_STEP_TICKS
from collect_dodeca_demos import POOL, COLOR_NAMES, BOX_HALF_RANGE, CYL_R_RANGE, CYL_H_RANGE, make_task, _sample_box, _sample_desktop

def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else 'D:/tagvla_ckpts/baseline/pretrained_model'
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
    policy, pre, post = load_policy(ckpt, 'cuda')
    runner = E.PolicyRunner(policy, pre, post)
    sim, renderer = E._make_sim_renderer()
    rng = np.random.default_rng(seed)
    name = POOL[int(rng.integers(len(POOL)))]
    color = COLOR_NAMES[int(rng.integers(len(COLOR_NAMES)))]
    if name == 'box':
        lo, hi = BOX_HALF_RANGE
        if rng.random() < 0.5:
            h = float(rng.uniform(lo, hi)); sim.activate(name, box_half=(h, h, h), color=color)
        else:
            hx = float(rng.uniform(1.4 * lo, hi)); hy = float(rng.uniform(lo, hx / 1.4)); hz = float(rng.uniform(lo, hi))
            sim.activate(name, box_half=(hx, hy, hz), color=color)
    elif name == 'cyl':
        sim.activate(name, cyl_r=float(rng.uniform(*CYL_R_RANGE)), cyl_h=float(rng.uniform(*CYL_H_RANGE)), color=color)
    else:
        sim.activate(name, color=color)
    if name == 'box':
        sz = sim.model.geom('box_body').size
        shape_word = 'cube' if abs(float(sz[0]) - float(sz[1])) < 0.004 else 'block'
    else:
        shape_word = {'cyl': 'cylinder', 'prism': 'prism'}[name]
    task = make_task(shape_word, color, rng)
    box_xy = _sample_box(rng)
    sim.set_box(*box_xy, yaw=float(rng.uniform(-math.pi, math.pi)))
    x, y, yaw = _sample_desktop(rng, box_xy)
    sim.place(x, y, yaw)
    runner.reset()
    goal = np.array([rad_to_ticks(float(q)) for q in sim.q_home], dtype=np.int64)
    target = goal.copy()
    print(f'obj=({x:.3f},{y:.3f}) box={box_xy} task={task!r} z_box_rest={sim.z_box_rest:.3f}')

    st = dict(approached=False, grasped=False, placed=False, lift_steps=0,
              success=False, hits=0, steps=0)
    servo_step = MAX_STEP_TICKS // 2
    max_steps = 800
    t0 = time.time()
    for step in range(max_steps):
        st['steps'] = step + 1
        top, wrist = E._render_policy(renderer, sim.data)
        state = sim.data.qpos[sim.qadr].astype(np.float32)
        batch = build_batch(top, wrist, state, task, 'cuda', pose=None)
        action = np.asarray(runner.select_action(batch), dtype=np.float64).reshape(-1)
        target[:] = [rad_to_ticks(float(a)) for a in action]
        E._servo_substep(sim, goal, target, servo_step)
        if not sim.finite():
            print('nan!'); break
        E._maybe_attach(sim)
        obj = sim.data.xpos[sim.body]
        grip = float(sim.data.qpos[sim.qadr[5]])
        inb = E._in_box(float(obj[0]), float(obj[1]), float(obj[2]), sim.z_box_rest, sim.box_xy)
        if step % 25 == 0 or (inb and st['lift_steps'] in (1, 99, 100)):
            print(f'step{step:4d} grip={grip:.2f} att={int(sim.attached)} '
                  f'obj=({obj[0]:.3f},{obj[1]:.3f},{obj[2]:.3f}) inb={int(inb)} '
                  f'lift={st["lift_steps"]} grasped={int(st["grasped"])}')
        if E._hold_step(sim, st):
            st['success'] = True
            print(f'SUCCESS at step {step}'); break
    print(f'done steps={st["steps"]} succ={st["success"]} placed={st["placed"]} '
          f'grasped={st["grasped"]} lift_max reached last={st["lift_steps"]} '
          f't={time.time()-t0:.0f}s')
    renderer.close()

if __name__ == '__main__':
    main()
