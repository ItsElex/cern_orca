# ORCA on Ubuntu 24.04 LTS (x86-64)

Install the OS prerequisites in a terminal on an Ubuntu desktop.

```bash
sudo apt update
sudo apt install git python3.12-venv curl libgl1 libegl1 libglfw3 desktop-file-utils xdg-utils libnotify-bin
```

For the transfer archive run `bash install.sh` from the extracted orca-ubuntu folder. This puts the entire working tree including hidden Git history in ~/cern_orca, creates ~/Projects/ORCA/orca and installs the offline app for your user. It refuses to replace an existing checkout or unrelated environment. Run it without sudo. Use a private transfer device. The archive includes local project history and robot network configuration.

If setup stops after copying the project, fix the reported issue and retry from the extracted orca-ubuntu directory with the command below.

```bash
ORCA_WHEELS="$PWD/wheels" bash ~/cern_orca/migration/setup.sh
```

For a future Git checkout that already contains these migration files, run `bash migration/setup.sh` from the project root to download pinned packages from PyPI. The pins cover the current simulation environment. Optional CAD and video tools have separate dependencies listed in the project README.

## Verify the new computer

Search Applications for **ORCA Motion Editor**. Run RJ45 and Bottle cap using Simulate. Check the 3D view, current panel and waypoint editor. The setup runs six offline checks. For the extended tests and standalone simulation use the following from Bash.

```bash
cd ~/cern_orca
source ~/Projects/ORCA/orca/bin/activate
git status -sb
python -B -m unittest discover -s tests
python -B run_sim.py
```

The dynamixel branch has local changes including file moves. Review and commit them on the new machine before pulling or switching branches. Git authentication and identity must be configured on the new computer. Keep the old computer and the archive until you have verified the migration and backed up your changes. Unsaved browser edits are in memory only. If you make further changes on the old machine after packaging, transfer those separately, including any motion_drafts directory.

## Separate hardware setup

The installer runs offline tests only. The digital twin, hardware coordinator and control GUI sources are included. The previous simulation environment did not include orca_core. Recover the correct hand model and calibration from the hardware setup and install the team's orca_core version before using the physical hand. Verify the USB adapter, permissions, network settings and read-only telemetry with your team before commissioning motion. Do not use simulation-only paths for hardware.

CRF is a separate CERN project. With CERN GitLab access, recreate the matching checkout if needed. The commands below run from the extracted orca-ubuntu directory and assume a new destination.

```bash
mkdir -p ~/Projects/Master
git clone https://gitlab.cern.ch/mro/robotics/cernroboticframework/cpproboticframework.git ~/Projects/Master/cpproboticframework
git -C ~/Projects/Master/cpproboticframework switch -c orca-baseline "$(cat reference/crf-revision.txt)"
cat reference/UR5.patch
```

The patch records the single local IP change for comparison only. Check the current lab network first. Follow your team's Ubuntu 24.04 build procedure for CRF. The checkout has an Ubuntu 24 CI image and scripts/docker/ubuntu24/Dockerfile. The old Arch build flags and binaries are intentionally excluded. The separate simulation example in reference/view_hand.py is optional.
