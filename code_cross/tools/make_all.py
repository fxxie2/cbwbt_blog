"""Makes the models of the robots whose files are not in this repository, from a copy of GMR (https://github.com/YanjieZe/GMR):
    git clone --depth 1 https://github.com/YanjieZe/GMR.git ../GMR && python tools/make_all.py ../GMR/assets"""
import subprocess
import sys
from pathlib import Path

HOME, assets = Path(__file__).resolve().parents[1], Path(sys.argv[1])
SOURCE = dict(agibot_x2="agibot_x2/x2_fist_scene.xml", booster_k1="booster_k1/K1_serial.xml", booster_t1="booster_t1/T1_serial.xml", fourier_n1="fourier_n1/n1_mocap.xml",
              hightorque_hi="hightorque_hi/hi_25dof.xml", kuavo_s45="kuavo_s45/biped_s45_collision.xml", tienkung="tienkung/mjcf/tienkung.xml", unitree_h1_2="unitree_h1_2/h1_2_handless.xml")
for name, path in SOURCE.items():
    if not (assets / path).exists():
        print(name, "skipped: no", assets / path)
        continue
    subprocess.run([sys.executable, HOME / "tools/make_robot.py", name, assets / path, "--motors", HOME / "motors" / f"{name}.json"], check=True, stdout=subprocess.DEVNULL)
    print(name, "made")
