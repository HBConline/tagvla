#!/bin/bash
# ROS 2 Humble 安装（WSL2 Ubuntu 22.04，TUNA 镜像源）
set -e
export DEBIAN_FRONTEND=noninteractive

apt-get update
apt-get install -y curl gnupg lsb-release

# key 用 Windows 侧预下载的本地文件（WSL 里 curl gh-proxy 会挂）
gpg --dearmor -o /usr/share/keyrings/ros2-latest-archive.gpg < /mnt/d/sim2sim-soarm101/assets/ros.key
echo "deb [arch=amd64 signed-by=/usr/share/keyrings/ros2-latest-archive.gpg] https://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu jammy main" \
  > /etc/apt/sources.list.d/ros2.list

apt-get update
apt-get install -y \
  ros-humble-desktop \
  ros-humble-moveit \
  ros-humble-ros2-control \
  ros-humble-ros2-controllers \
  ros-humble-joint-state-publisher-gui \
  ros-humble-xacro \
  ros-humble-cv-bridge \
  python3-colcon-common-extensions \
  python3-rosdep \
  python3-vcstool

# 默认 source ROS（全用户生效）
echo "source /opt/ros/humble/setup.bash" > /etc/profile.d/ros2.sh
chmod +x /etc/profile.d/ros2.sh
echo "ROS2_INSTALL_DONE"
