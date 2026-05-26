# Movement Model For The Report

The current replay model is a guided training trajectory with minimum-jerk
smoothing and GA-based subject personalization.

The GA is not used as a frame-by-frame trajectory generator. Instead, the GA
learns subject-specific movement characteristics from training data, such as:

- joint amplitude
- peak angle
- movement timing / time to peak
- smoothness
- wrist rotation range
- finger curl range

The training JSON files are the main source of the movement sequence. They
describe how the subject actually moved during `move1`, `move2`, and `move3`.
The replay code selects representative training trajectories, checks the GA
profile against those recordings, and then applies a controlled GA influence to
make the replay more subject-specific without letting incorrect GA values
dominate the motion.

Between trajectory samples, the replay uses minimum-jerk interpolation:

```text
s(t) = 10t^3 - 15t^4 + 6t^5
```

This model is commonly used in human motor-control research because natural arm
movements often minimize jerk, meaning they avoid abrupt changes in
acceleration. It gives smooth starts and stops, which is also safer for the
robot.

Minimum-jerk interpolation is commonly used in human motor-control research
because natural arm movements often avoid abrupt changes in acceleration. This
creates smoother starts/stops than direct frame jumps.

In short:

```text
Camera live recognition
    -> subject + movement
Subject training files
    -> recorded movement shape and timing
GA profile
    -> subject-specific amplitude/style adjustment
Minimum-jerk interpolation
    -> smoother robot joint trajectory
Command JSON / simulation / CAN
    -> robot movement preview or actuation
```

This makes the system personalized without requiring the GA to reconstruct a
complete motion sequence frame by frame.
