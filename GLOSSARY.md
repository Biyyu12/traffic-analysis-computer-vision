# Traffic Analytics

Domain for observing road **Cameras**, tracking **Vehicles**, estimating speed and direction, and recording **Violations** for traffic monitoring and external integration.

## Language

**Camera**:
A single video feed source observing a road segment, whether from a recorded file or a live stream, identified by a unique ID and paired with its **Calibration**.
_Avoid_: CCTV, video, input, stream

**Calibration**:
The geometric mapping from image coordinates to real-world ground distances for a **Camera**, used to estimate **Vehicle** speed and validate travel direction.
_Avoid_: Homography config, setup, ROI (when referring specifically to the distance mapping)

**Vehicle**:
A tracked road user belonging to one of the four supported classes: motorcycle, car, bus, or truck.
_Avoid_: Object, car (as a generic label for all vehicles), target

**Violation**:
A recorded anomaly triggered when a **Vehicle** breaks a configured traffic rule, starting with **Overspeed** and **Wrong-Way**. At most one **Violation** of each type is recorded per **Vehicle** per **Camera**.
_Avoid_: Anomaly, pelanggar, alert (an alert is a notification about a **Violation**)

**Overspeed**:
A **Violation** recorded when a **Vehicle**'s estimated speed exceeds the speed limit configured for its **Camera**.
_Avoid_: Speeding, ngebut

**Wrong-Way**:
A **Violation** recorded when a **Vehicle** travels opposite to the permitted direction vector configured for its **Camera**.
_Avoid_: Lawan arah, reverse driving

**Counting Line**:
A virtual line segment configured on a **Camera** view used to detect when a **Vehicle** crosses and should be counted once.
_Avoid_: Tripwire, border, ROI

**Passage**:
A single recorded event produced when a tracked **Vehicle** crosses a **Camera**'s **Counting Line**, carrying its class, direction, and estimated speed.
_Avoid_: Count, hit, log entry

**Evidence Snapshot**:
A single captured image frame saved when a **Violation** is first detected, serving as visual proof for review and external integrations.
_Avoid_: Screenshot, photo, capture
