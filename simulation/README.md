There are two scripts that need to run at the same time, `replay_profile_sim2.py` and `simTestDVA513.py` which is found in the simulation_file folder.

`replay_profile_sim2.py` takes a user profile and sends the angles from it through a socket.<br>
`simTestDVA513.py` receives the angles and simulates the movement.

First you need to clone the LIMB-HT25 repo to get all of the simulation files needed:<br>
`git clone https://github.com/MDU-C2/LIMB-HT25.git`

Then copy `simTestDVA513.py` into the "LIMB Simulation" folder in the LIMB-HT25 repo you just cloned.

Then open the terminal from the "LIMB Simulation" folder (T1) and open another terminal from the simulation folder in our repo "LIMB-SVA513" (T2).

### In T1
Run the simulation program:<br>
`python simTestDVA513.py`
##### Dependencies
You may have to install PyBullet and PyGame:<br>
`pip install pybullet`<br>
`pip install pygame`
##### Move around in the simulation and exit
`Esc` to exit the simulation.

`Ctrl+Hold Right Click` to look around.

`Ctrl+Hold Middle Click` to move the camera.

`Scroll Up/Scroll Down` to zoom in/zoom out.
### In T2
When the simulation is running, run the other script:<br>
`python replay_profile_sim2.py [user_profile.json] [move#]`

Replace [profile.json] with the profile you want to use.<br>
Replace [move#] with the move you want to replay: move1, move2 or move3
##### Dry run
To test if the setup works do a dry run:<br>
`python replay_profile_sim2.py [profile.json] [move#] --dry-run` (the same command as above but with the `--dry-run` flag)

If it works you should not get any errors and the output angles should print in the terminal.
