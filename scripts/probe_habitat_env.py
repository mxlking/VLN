import traceback

def main():
    try:
        import habitat
        import habitat.gym
        import habitat_extensions.measures
        import habitat_extensions.maps
        # 先用官方示例配置思路：
        # 你本地如果没有这个具体 yaml，可以换成你安装里存在的任意导航配置
        config_path = "configs/vln_ce_r2r.yaml"

        print(f"Trying config: {config_path}")
        config = habitat.get_config(config_path)
        env = habitat.gym.make_gym_from_config(config)

        print("=== ENV CREATED ===")
        print("env type:", type(env))
        print("action_space:", env.action_space)
        print("observation_space:", env.observation_space)

        out = env.reset()
        print("\n=== RESET OUTPUT ===")
        print("reset type:", type(out))

        if isinstance(out, tuple):
            print("reset tuple len:", len(out))
            for i, x in enumerate(out):
                print(f"  reset[{i}] type:", type(x))
                if isinstance(x, dict):
                    print(f"  reset[{i}] keys:", list(x.keys()))
        elif isinstance(out, dict):
            print("reset keys:", list(out.keys()))

        # 尝试一个动作
        if hasattr(env.action_space, "sample"):
            action = env.action_space.sample()
        else:
            action = 0

        step_out = env.step(action)
        print("\n=== STEP OUTPUT ===")
        print("step type:", type(step_out))

        if isinstance(step_out, tuple):
            print("step tuple len:", len(step_out))
            for i, x in enumerate(step_out):
                print(f"  step[{i}] type:", type(x))
                if isinstance(x, dict):
                    print(f"  step[{i}] keys:", list(x.keys()))


        obs = env.reset()

        print(type(obs["instruction"]))
        print(obs["instruction"])

        print(type(obs["gps"]), obs["gps"])
        print(type(obs["compass"]), obs["compass"])

        print("rgb shape:", obs["rgb"].shape, obs["rgb"].dtype)
        print("depth shape:", obs["depth"].shape, obs["depth"].dtype)

        env.close()
        print("\nProbe finished successfully.")

    except Exception as e:
        print("\nProbe failed.")
        traceback.print_exc()

if __name__ == "__main__":
    main()