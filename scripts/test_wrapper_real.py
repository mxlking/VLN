import habitat
import habitat.gym

from env_wrappers.habitat_vln_wrapper import HabitatVLNWrapper, HabitatVLNWrapperConfig
import habitat_extensions.measures
import habitat_extensions.maps


def main():
    # 1) 用你已经验证能跑的配置
    config_path = "configs/vln_ce_r2r.yaml"
    config = habitat.get_config(config_path)
    env = habitat.gym.make_gym_from_config(config)

    # 2) 创建 wrapper
    wrapper_cfg = HabitatVLNWrapperConfig(
        use_precomputed_vis_feat=False,
        require_teacher_action=False,
        use_shortest_path_teacher=True,   # 打开这个
        teacher_goal_radius_override=None,
        teacher_return_one_hot=False,
        teacher_stop_on_error=True,
    )
    wrapper = HabitatVLNWrapper(env, wrapper_cfg)


    wrapped = wrapper.reset()
    print("reset teacher_action:", wrapped["teacher_action"])

    wrapped2 = wrapper.step(1)
    print("step teacher_action:", wrapped2["teacher_action"])

    
    # 3) 测 reset
    wrapped = wrapper.reset()
    print("=== WRAPPED RESET ===")
    print(type(wrapped["instruction"]), wrapped["instruction"])
    print("pose:", wrapped["pose"])
    print(type(wrapped["rgb"]), wrapped["rgb"].shape, wrapped["rgb"].dtype)
    print(type(wrapped["depth"]), wrapped["depth"].shape, wrapped["depth"].dtype)
    print("teacher_action:", wrapped["teacher_action"])
    print("done:", wrapped["done"], "reward:", wrapped["reward"])

    # 4) 再测一步 step
    wrapped2 = wrapper.step(1)   # 1 = move_forward
    print("\n=== WRAPPED STEP ===")
    print(type(wrapped2["instruction"]), wrapped2["instruction"])
    print("pose:", wrapped2["pose"])
    print(type(wrapped2["rgb"]), wrapped2["rgb"].shape, wrapped2["rgb"].dtype)
    print(type(wrapped2["depth"]), wrapped2["depth"].shape, wrapped2["depth"].dtype)
    print("teacher_action:", wrapped2["teacher_action"])
    print("done:", wrapped2["done"], "reward:", wrapped2["reward"])

    env.close()

if __name__ == "__main__":
    main()