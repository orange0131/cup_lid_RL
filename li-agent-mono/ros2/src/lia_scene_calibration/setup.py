from glob import glob
from setuptools import find_packages, setup

package_name = "lia_scene_calibration"

setup(
    name=package_name,
    version="0.1.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools", "lia-robots>=0.1.0,<0.2"],
    extras_require={"test": ["pytest"]},
    zip_safe=True,
    maintainer="user",
    maintainer_email="user@example.com",
    description="ROS entry adapters for lia-robots calibration and external tabletop geometry.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "installation-tf-publisher = "
            "lia_scene_calibration.installation_tf_publisher:main",
            "scene-tf-publisher = lia_scene_calibration.calibrated_tf_publisher:main",
            "tabletop-scene-publisher = "
            "lia_scene_calibration.tabletop_scene_publisher:main",
        ],
    },
)
