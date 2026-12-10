from glob import glob
from setuptools import find_packages, setup

package_name = "lia_sam3_segmentation"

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
    install_requires=["setuptools"],
    extras_require={"test": ["pytest"]},
    zip_safe=True,
    maintainer="user",
    maintainer_email="user@example.com",
    description="SAM3 text-prompt segmentation wrapper for lemon cutting capabilities.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "sam3-segment-by-text = lia_sam3_segmentation.segment_by_text_server:main",
            "sam3-segment-summary = lia_sam3_segmentation.segment_by_text_client:main",
        ],
    },
)
