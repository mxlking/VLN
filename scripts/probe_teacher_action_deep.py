import habitat
import habitat.gym

import habitat_extensions.measures
import habitat_extensions.maps
def safe_attr_names(obj, limit=80):
    try:
        if hasattr(obj, "__dict__"):
            return list(obj.__dict__.keys())[:limit]
        return []
    except Exception:
        return []


def safe_print_header(title):
    print("\n" + "=" * 20, title, "=" * 20)


def safe_getattr(obj, name, default=None):
    try:
        return getattr(obj, name, default)
    except Exception:
        return default


def try_print_dict_like(name, obj, limit=30):
    safe_print_header(name)
    print("type:", type(obj))
    try:
        if hasattr(obj, "keys"):
            keys = list(obj.keys())
            print("keys:", keys[:limit])
            for k in keys[: min(len(keys), 10)]:
                try:
                    print(f"  {k}: type={type(obj[k])}")
                except Exception as e:
                    print(f"  {k}: read failed: {e}")
        else:
            print("not dict-like")
    except Exception as e:
        print("inspect failed:", e)


def try_print_attrs(name, obj, limit=80):
    safe_print_header(name)
    print("type:", type(obj))
    attrs = safe_attr_names(obj, limit=limit)
    print("attrs:", attrs)


def main():
    config_path = "configs/vln_ce_r2r.yaml"
    config = habitat.get_config(config_path)
    env = habitat.gym.make_gym_from_config(config)

    obs = env.reset()

    core_env = env.habitat_env
    task = core_env._task
    episode = core_env._current_episode
    sim = core_env._sim

    # 1) task / episode / sim 基础探测
    try_print_attrs("task", task)
    try_print_attrs("episode", episode)
    try_print_attrs("sim", sim)

    # 2) episode 常见字段
    for field in [
        "goals",
        "reference_path",
        "shortest_paths",
        "start_position",
        "start_rotation",
        "scene_id",
        "instruction",
    ]:
        val = safe_getattr(episode, field, None)
        safe_print_header(f"episode.{field}")
        print("type:", type(val))
        print("value:", val if isinstance(val, (int, float, str, list, tuple, dict)) else repr(val))

    # 3) goals 深挖
    goals = safe_getattr(episode, "goals", None)
    safe_print_header("episode.goals deep")
    if goals is None:
        print("goals is None")
    else:
        print("len(goals):", len(goals) if hasattr(goals, "__len__") else "N/A")
        if hasattr(goals, "__len__") and len(goals) > 0:
            g0 = goals[0]
            print("goal[0] type:", type(g0))
            print("goal[0] attrs:", safe_attr_names(g0))
            for field in ["position", "radius", "view_points"]:
                val = safe_getattr(g0, field, None)
                print(f"goal[0].{field}: type={type(val)} value={repr(val)}")

    # 4) instruction 深挖
    instr = safe_getattr(episode, "instruction", None)
    safe_print_header("episode.instruction deep")
    print("type:", type(instr))
    if instr is not None:
        print("attrs:", safe_attr_names(instr))
        for field in ["text", "instruction_text", "tokens"]:
            val = safe_getattr(instr, field, None)
            print(f"instruction.{field}: type={type(val)} value={repr(val)}")

    # 5) task 常见 teacher 线索
    for field in [
        "measurements",
        "actions",
        "sensor_suite",
        "follower",
        "shortest_path_follower",
        "_sim",
    ]:
        val = safe_getattr(task, field, None)
        safe_print_header(f"task.{field}")
        print("type:", type(val))
        if val is not None:
            print("attrs:", safe_attr_names(val))

    # 6) measurements 如果存在，看看里面有什么
    measurements = safe_getattr(task, "measurements", None)
    if measurements is not None:
        try_print_attrs("task.measurements deep", measurements)
        # 常见内部容器
        for field in ["measures", "_measures"]:
            val = safe_getattr(measurements, field, None)
            safe_print_header(f"task.measurements.{field}")
            print("type:", type(val))
            if hasattr(val, "keys"):
                print("keys:", list(val.keys()))
            else:
                print("value:", repr(val))

    # 7) 看 sim / pathfinder 能否用
    safe_print_header("sim pathfinder")
    pf = safe_getattr(sim, "pathfinder", None)
    print("type:", type(pf))
    if pf is not None:
        print("attrs:", safe_attr_names(pf, limit=50))

    env.close()


if __name__ == "__main__":
    main()