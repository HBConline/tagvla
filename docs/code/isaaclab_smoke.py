# Isaac Lab 冒烟：Newton 后端 headless，落箱子，步进 100 次
from isaaclab.app import launch_simulation
from isaaclab_newton.physics import FeatherstoneSolverCfg, NewtonCfg

# Featherstone: 默认 mjwarp 求解器要求模型至少一个关节
with launch_simulation(NewtonCfg(solver_cfg=FeatherstoneSolverCfg()), {"headless": True}) as physics_cfg:
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg, SimulationContext

    sim = SimulationContext(SimulationCfg(device="cuda:0", dt=0.01, physics=physics_cfg))
    print("physics:", type(physics_cfg).__name__, "| device:", sim.cfg.device)

    # 地面用大平板箱子（GroundPlaneCfg 要从 NVIDIA S3 下载 USD，被墙）
    floor = sim_utils.CuboidCfg(
        size=(20.0, 20.0, 0.1),
        mass_props=sim_utils.MassCfg(mass=0.0),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.38, 0.42)),
    )
    floor.func("/World/ground", floor, translation=(0.0, 0.0, -0.05))

    cube = sim_utils.CuboidCfg(
        size=(0.2, 0.2, 0.2),
        mass_props=sim_utils.MassCfg(mass=1.0),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.2, 0.1)),
        collision_props=sim_utils.CollisionPropertiesCfg(),
    )
    cube.func("/World/cube", cube, translation=(0.0, 0.0, 1.0))

    sim.reset()
    for _ in range(100):
        sim.step()
    print("OK stepped 100 | dt:", sim.cfg.dt, "| sim time:", 100 * sim.cfg.dt)
