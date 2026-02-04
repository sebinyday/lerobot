#!/bin/bash
# Quick setup test script for xArm7 data collection

echo "========================================"
echo "xArm7 Data Collection - Setup Test"
echo "========================================"
echo ""

# Test 1: xArm Connection
echo "1️⃣  Testing xArm7 connection..."
python3 << 'EOF'
from xarm.wrapper import XArmAPI
try:
    arm = XArmAPI('192.168.1.218', is_radian=True)
    arm.connect()
    code, state = arm.get_state()
    if code == 0:
        print("   ✅ xArm7 connected successfully")
        code, pos = arm.get_position(is_radian=True)
        print(f"   📍 Position: x={pos[0]:.1f}, y={pos[1]:.1f}, z={pos[2]:.1f} mm")
    else:
        print(f"   ❌ xArm7 connection failed (code: {code})")
    arm.disconnect()
except Exception as e:
    print(f"   ❌ Error: {e}")
EOF

echo ""

# Test 2: Camera
echo "2️⃣  Testing camera..."
python3 << 'EOF'
import cv2
try:
    cap = cv2.VideoCapture('/dev/video2')
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"   ✅ Camera working - Resolution: {frame.shape}")
        else:
            print("   ❌ Failed to read frame")
    else:
        print("   ❌ Failed to open camera")
    cap.release()
except Exception as e:
    print(f"   ❌ Error: {e}")
EOF

echo ""

# Test 3: Network
echo "3️⃣  Testing network..."
if ping -c 1 -W 2 192.168.1.218 &> /dev/null; then
    echo "   ✅ xArm7 reachable via network"
else
    echo "   ❌ Cannot reach xArm7 at 192.168.1.218"
fi

echo ""

# Test 4: Python packages
echo "4️⃣  Testing Python packages..."
python3 << 'EOF'
try:
    import lerobot
    print("   ✅ lerobot installed")
except:
    print("   ❌ lerobot not found")

try:
    import lerobot_robot_xarm
    print("   ✅ lerobot_robot_xarm installed")
except:
    print("   ❌ lerobot_robot_xarm not found")

try:
    import lerobot_teleoperator_teleop
    print("   ✅ lerobot_teleoperator_teleop installed")
except:
    print("   ❌ lerobot_teleoperator_teleop not found")

try:
    from xarm.wrapper import XArmAPI
    print("   ✅ xarm-python-sdk installed")
except:
    print("   ❌ xarm-python-sdk not found")
EOF

echo ""

# Test 5: Disk space
echo "5️⃣  Checking disk space..."
AVAILABLE=$(df -h . | awk 'NR==2 {print $4}')
echo "   💾 Available space: $AVAILABLE"

echo ""
echo "========================================"
echo "Setup test complete!"
echo ""
echo "If all tests passed, you can start recording:"
echo "  bash record.sh"
echo ""
echo "Or read the detailed guide:"
echo "  cat COLLECTION_GUIDE.md"
echo "========================================"
