# Movement Model For The Report

The current replay model is a waypoint-based minimum-jerk movement model.

The GA is not used as a frame-by-frame trajectory generator. Instead, the GA
learns subject-specific movement characteristics from training data:

- start angle
- peak angle
- movement timing / time to peak
- smoothness
- wrist rotation range
- finger curl range

For each movement (`move1`, `move2`, `move3`), the system defines a safe set of
robot joint-space waypoints. These waypoints describe the rough structure of the
movement, for example:

- start near the table
- move toward the target posture
- reach the movement peak
- return or partially return safely

The selected subject profile then personalizes the waypoint trajectory. The
subject's GA profile changes how far each joint moves and slightly shifts the
timing of the peak. This means two subjects can perform the same movement type,
but the robot executes it using that subject's characteristic range and timing.

Between waypoints, the trajectory is generated with a minimum-jerk interpolation:

```text
s(t) = 10t^3 - 15t^4 + 6t^5
```

This model is commonly used in human motor-control research because natural arm
movements often minimize jerk, meaning they avoid abrupt changes in
acceleration. It gives smooth starts and stops, which is also safer for the
robot.

In short:

```text
Camera live recognition
    -> subject + movement
GA profile
    -> subject-specific movement characteristics
Safe waypoint template
    -> movement structure
Minimum-jerk interpolation
    -> smooth robot trajectory
CAN replay
    -> robot joint commands
```

This makes the system personalized without requiring the GA to reconstruct a
complete motion sequence frame by frame.
