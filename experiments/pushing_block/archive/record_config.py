"""
Configuration for recording pushing block dataset with xArm7
Run with:
    lerobot-record \
        --robot.type=lerobot_robot_xarm \
        --robot.ip=192.168.1.218 \
        --robot.cameras.realsense.type=opencv \
        --robot.cameras.realsense.index_or_path=0 \
        --robot.cameras.realsense.width=640 \
        --robot.cameras.realsense.height=480 \
        --robot.cameras.realsense.fps=30 \
        --teleop.type=lerobot_teleoperator_teleop \
        --teleop.port=4443 \
        --teleop.host=0.0.0.0 \
        --teleop.use_gripper=false \
        --dataset.repo_id=sebin/xarm7_pushing_block \
        --dataset.num_episodes=50 \
        --dataset.single_task="Push block to target"
"""
