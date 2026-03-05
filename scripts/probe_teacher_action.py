import habitat
import habitat.gym
import habitat_extensions.measures
import habitat_extensions.maps


def safe_print(name, obj):
    try:
        print(f"\n=== {name} ===")
        print("type:", type(obj))
        if hasattr(obj, "__dict__"):
            print("attrs:", list(obj.__dict__.keys())[:50])
        else:
            print(obj)
    except Exception as e:
        print(f"{name} inspect failed:", e)

def main():
    config_path = "configs/vln_ce_r2r.yaml"
    config = habitat.get_config(config_path)
    env = habitat.gym.make_gym_from_config(config)

    # reset 一次，确保 episode/task 初始化
    obs = env.reset()

    safe_print("env", env)

    # 尝试常见入口
    if hasattr(env, "unwrapped"):
        safe_print("env.unwrapped", env.unwrapped)

    # GymHabitatEnv 常见内部层
    for name in ["habitat_env", "_env", "env"]:
        if hasattr(env, name):
            safe_print(f"env.{name}", getattr(env, name))

    # 尝试继续向里找 task
    candidates = []
    for obj_name in ["env", "env.unwrapped"]:
        try:
            obj = eval(obj_name)
            candidates.append((obj_name, obj))
        except Exception:
            pass

    extra = []
    for base_name, base_obj in candidates:
        for name in ["habitat_env", "_env", "env", "task", "_task"]:
            if hasattr(base_obj, name):
                extra.append((f"{base_name}.{name}", getattr(base_obj, name)))

    for n, o in extra:
        safe_print(n, o)

    # 看 reset 后有没有 current episode
    for obj_name in ["env", "env.unwrapped"]:
        try:
            obj = eval(obj_name)
            for name in ["current_episode", "_current_episode", "episode_iterator"]:
                if hasattr(obj, name):
                    safe_print(f"{obj_name}.{name}", getattr(obj, name))
        except Exception:
            pass

    env.close()

if __name__ == "__main__":
    main()