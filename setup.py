from setuptools import setup, find_packages

setup(
    name="rfp-management-app",
    version="0.1.0",
    description="RFP Management System with RAG, Chat, and Proposal Generation",
    packages=find_packages(exclude=("tests",)),
    include_package_data=True,
    install_requires=[],
    entry_points={
        "console_scripts": [
            # This will allow: python -m backend.database.database if needed
        ]
    },
    python_requires=">=3.10",
)
