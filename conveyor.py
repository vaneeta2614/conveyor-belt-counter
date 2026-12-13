"""Conveyor belt counter: object count, object speed, belt speed.

Usage:
  python conveyor.py --source video.mp4 --width-cm 30 --length-cm 80
  python conveyor.py --source 0 --width-cm 30 --length-cm 80     (webcam)

The video must START with about 1 second of EMPTY belt.
On first run, click 4 belt corners: top-left, top-right, bottom-right, bottom-left.
"Left to right" must be the direction of belt movement (or the reverse).
"""
import argparse, json, os, time
from collections import deque
import cv2
import numpy as np

PX = 8  # pixels per cm in the top-down view


def pick_corners(frame):
    pts = []
    def click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([x, y])
    cv2.namedWindow("calibrate")
    cv2.setMouseCallback("calibrate", click)
    while len(pts) < 4:
        view = frame.copy()
        for p in pts:
            cv2.circle(view, tuple(p), 5, (0, 0, 255), -1)
        cv2.putText(view, "Click TL, TR, BR, BL of belt (Esc quits)", (10, 30), 0, 0.7, (0, 0, 255), 2)
        cv2.imshow("calibrate", view)
        if cv2.waitKey(20) == 27:
            raise SystemExit
    cv2.destroyWindow("calibrate")
    return pts


def to_lab(img):
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] -= np.median(lab[:, :, 0])  # cancels overall light changes
    return lab


def segment(lab, belt_lab, thresh, min_area):
    """Pixels that differ from the belt colour, with touching objects split."""
    d = lab - belt_lab
    d[:, :, 0] *= 0.5  # brightness is less reliable than colour
    mask = (np.linalg.norm(d, axis=2) > thresh).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    n, labels = cv2.connectedComponents(mask)
    objects = []
    for i in range(1, n):
        blob = labels == i
        if blob.sum() < min_area:
            continue
        if blob[:, 0].any() or blob[:, -1].any():
            continue  # half-visible at entry/exit: its centre would give a wrong speed
        # Cores = the thick centre of each object. Touching objects give 2+ cores.
        core = (blob & (dist > 0.65 * dist[blob].max())).astype(np.uint8)
        m, _, stats, cents = cv2.connectedComponentsWithStats(core)
        parts = [cents[j] for j in range(1, m) if stats[j, cv2.CC_STAT_AREA] > 0.05 * min_area]
        if len(parts) <= 1:
            ys, xs = np.nonzero(blob)
            parts = [np.array([xs.mean(), ys.mean()])]
        objects += parts
    return objects, mask


def belt_flow(prev, gray, mask, dt):
    """Belt velocity (cm/s along x) from texture on the belt, objects excluded."""
    free = cv2.erode(cv2.bitwise_not(mask), np.ones((11, 11), np.uint8))
    p0 = cv2.goodFeaturesToTrack(prev, 200, 0.01, 7, mask=free)
    if p0 is None or len(p0) < 8:
        return None
    lk = dict(winSize=(31, 31), maxLevel=3)
    p1, ok, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p0, None, **lk)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, p1, None, **lk)
    good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm((back - p0).reshape(-1, 2), axis=1) < 0.5)
    if good.sum() < 8:
        return None
    dx = (p1 - p0).reshape(-1, 2)[good, 0]
    return float(np.median(dx)) / PX / dt


class Track:
    def __init__(self, pos, t):
        self.pos, self.t = pos, t
        self.history = deque([(t, pos[0])], maxlen=60)
        self.hits, self.missed, self.counted, self.id = 1, 0, False, None
        self.start_x = pos[0]

    def speed(self):
        recent = [(t, x) for t, x in self.history if self.t - t <= 0.6]
        if len(recent) < 4:
            return None
        t, x = np.array(recent).T
        return abs(np.polyfit(t, x, 1)[0]) / PX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--width-cm", type=float, required=True, help="real width across the belt")
    ap.add_argument("--length-cm", type=float, required=True, help="real length of the clicked area")
    ap.add_argument("--thresh", type=float, default=25, help="object vs belt colour difference")
    ap.add_argument("--min-area-cm2", type=float, default=6)
    ap.add_argument("--calib", default="calib.json")
    ap.add_argument("--output", default="output.mp4")
    ap.add_argument("--no-window", action="store_true")
    a = ap.parse_args()

    live = a.source.isdigit()
    cap = cv2.VideoCapture(int(a.source) if live else a.source)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Cannot read video source")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    if os.path.exists(a.calib):
        corners = json.load(open(a.calib))
    else:
        corners = pick_corners(frame)
        json.dump(corners, open(a.calib, "w"))
    W, H = int(a.length_cm * PX), int(a.width_cm * PX)
    M = cv2.getPerspectiveTransform(np.float32(corners), np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    Minv = np.linalg.inv(M)

    # Learn the empty belt colour from the first second.
    samples = []
    for _ in range(int(fps)):
        samples.append(to_lab(cv2.warpPerspective(frame, M, (W, H))))
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("Video too short")
    belt_lab = np.median(np.concatenate([s.reshape(-1, 3) for s in samples]), axis=0)

    writer = cv2.VideoWriter(a.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
    tracks, count, belt_v, prev = [], 0, 0.0, None
    line_x, frame_no = W * 0.5, 0
    last_t = time.time()

    while ok:
        start = time.time()
        if live:
            t = start
            dt, last_t = max(t - last_t, 1e-3), t
        else:
            t, dt = frame_no / fps, 1 / fps
        top = cv2.warpPerspective(frame, M, (W, H))
        gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
        detections, mask = segment(to_lab(top), belt_lab, a.thresh, a.min_area_cm2 * PX * PX)

        flow_ok = False
        if prev is not None:
            v = belt_flow(prev, gray, mask, dt)
            if v is not None:
                belt_v, flow_ok = 0.8 * belt_v + 0.2 * v, True
        prev = gray

        # Match: predict each track using belt speed, then take closest pairs first.
        pairs = []
        for i, tr in enumerate(tracks):
            pred = tr.pos + np.array([belt_v * PX * (t - tr.t), 0])
            for j, det in enumerate(detections):
                dist = np.linalg.norm(pred - det)
                if dist < 6 * PX:
                    pairs.append((dist, i, j))
        used_t, used_d = set(), set()
        for _, i, j in sorted(pairs):
            if i in used_t or j in used_d:
                continue
            used_t.add(i)
            used_d.add(j)
            tr, old_x = tracks[i], tracks[i].pos[0]
            tr.pos, tr.t, tr.hits, tr.missed = detections[j], t, tr.hits + 1, 0
            tr.history.append((t, tr.pos[0]))
            crossed = (old_x - line_x) * (tr.pos[0] - line_x) <= 0 and abs(tr.start_x - line_x) > PX
            if crossed and not tr.counted and tr.hits >= 3:
                count += 1
                tr.counted, tr.id = True, count
        for i, tr in enumerate(tracks):
            if i not in used_t:
                tr.missed += 1
        tracks = [tr for tr in tracks if tr.missed <= 8]
        tracks += [Track(d, t) for j, d in enumerate(detections) if j not in used_d]

        # Draw on the original camera frame.
        def cam(p):
            q = cv2.perspectiveTransform(np.float32([[p]]), Minv)[0][0]
            return int(q[0]), int(q[1])
        cv2.polylines(frame, [np.int32(corners)], True, (0, 255, 255), 2)
        cv2.line(frame, cam([line_x, 0]), cam([line_x, H]), (0, 0, 255), 2)
        for tr in tracks:
            if tr.missed or tr.hits < 3:
                continue
            x, y = cam(tr.pos)
            s = tr.speed()
            label = (f"#{tr.id} " if tr.id else "") + (f"{s:.1f} cm/s" if s is not None else "")
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
            cv2.putText(frame, label, (x - 30, y - 10), 0, 0.5, (0, 255, 0), 2)
        if not flow_ok:
            status = "NO BELT TEXTURE"
        else:
            status = "STOPPED" if abs(belt_v) < 0.5 else "RUNNING"
        rate = 1 / max(time.time() - start, 1e-6)
        cv2.rectangle(frame, (0, 0), (330, 100), (0, 0, 0), -1)
        for k, text in enumerate([f"Count: {count}", f"Belt: {abs(belt_v):.1f} cm/s ({status})",
                                  f"Processing: {rate:.0f} FPS"]):
            cv2.putText(frame, text, (10, 28 + 30 * k), 0, 0.65, (255, 255, 255), 2)
        writer.write(frame)
        if not a.no_window:
            cv2.imshow("conveyor", frame)
            if cv2.waitKey(1) == 27:
                break
        ok, frame = cap.read()
        frame_no += 1

    writer.release()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Total count: {count}")


if __name__ == "__main__":
    main()
