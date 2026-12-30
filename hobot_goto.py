#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hobot_goto.py — поехать в четыре угла моторов и СТОЯТЬ там до следующей команды. (Claude, 11.11.2026)

Режим скорости, как у колец (hobot.py): те же моторы, тот же регулятор (скорость = опорная скорость + kp × ошибка),
та же быстрая шина (120 тактов в секунду) и те же защиты (ток, напряжение, температура, ошибка слежения, предел
троса 175°). Пока программа ждёт следующую команду, она каждые 8 мс держит моторы там, где их поставила.

ЗАПУСК (из папки, где лежит hobot.py)
    python3 hobot_goto.py                     углы вводишь, когда программа спросит
    python3 hobot_goto.py 30 -30 45 -45       сразу поехать сюда, потом ждать следующую команду
    python3 hobot_goto.py --speed 38          быстрее (по умолчанию 20 град/с, можно 3…40)
    python3 hobot_goto.py --wizard            углы вводить так, как их показывает Dynamixel Wizard

КОМАНДЫ (когда видишь «>»)
    30 -30 45 -45   id0 id1 id2 id3: поехать (все четыре трогаются и приезжают вместе, плавно) и стоять
    0               выпрямиться (все моторы в 0)
    Enter           где моторы сейчас: угол, ошибка, ток
    q               выпрямиться, выключить момент, выйти
    Ctrl+C          стоп прямо тут: скорость 0, момент выключен (редукторы держат хобот согнутым)
    Команда, набранная во время движения, выполнится, когда хобот доедет.

УГЛЫ
    Градусы мотора от механического нуля (прямой хобот = все моторы на 0). Знак — как в логах и датасете
    (колонки id0_meas_deg … id3_meas_deg): плюс = мотор наматывает свой трос. Поэтому ответ модели из ml_learn
    можно вводить как есть. В Dynamixel Wizard знак обратный (у всех четырёх моторов WIND = −1): +30 здесь =
    −30 в Wizard. С --wizard вводишь числа как в Wizard.
    Пары зеркальные: ID1 = −ID0, ID3 = −ID2 (один трос наматывается, противоположный отпускается на столько же),
    так записан весь датасет. Если пара не зеркальная (у XGBoost расхождение бывает до ~10°), программа берёт
    середину: ID0, ID1 = 50, −40 -> 45, −45 и пишет об этом. Расхождение больше 20° — скорее ошибка в знаке:
    не едет. С --exact числа идут как есть, но только если расхождение не больше 5° (больше: оба троса пары
    тянут друг против друга или оба провисают).
    Каждый угол — не дальше 175° от нуля (предел троса).

ИЗ СВОЕЙ ПРОГРАММЫ НА PYTHON (например: модель -> углы -> робот -> OptiTrack)
    import hobot_goto
    with hobot_goto.connect() as robot:        # спросит GO, включит момент; хобот держится, где стоит
        robot.go_to(30, -30, 45, -45)           # едет; возвращается, когда приехал
        robot.hold(3)                           # стоит 3 с (держит моторы и пишет лог)
    # после with: выпрямился, момент выключен (при ошибке или Ctrl+C — стоп на месте, момент выключен)

ЛОГ: Logs/velocity_goto_<дата>.csv — те же колонки, что у колец (графики: python3 plot_run.py <csv>; склейка
с OptiTrack: merge_optitrack.py). Колонка ring = номер цели (0 = где хобот стоял при включении), phase =
center / hold / move. Рядом _simple.csv (углы как в Wizard) и _info.json (все цели, ошибки, токи).
"""
import argparse
import csv
import math
import os
import queue
import sys
import threading
import time
import types
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import hobot as v25          # noqa: E402  same motors, control law, fast bus and protections as the rings
import fastbus               # noqa: E402

VERSION = 'hobot_goto.py (11.11.2026): go to four motor angles and hold them; velocity mode, fast bus'
LIMIT_DEG = v25.MAX_RADIUS_DEG   # 175: past this the spools run out of cable (3 Nov)
MIRROR_MAX_DEG = 20.0            # a pair this far from a mirror is a sign mistake -> not moving
EXACT_MAX_DEG = 5.0              # --exact: a pair at most this far from a mirror is driven as given
NOTE_DEG = 0.5                   # below this a pair counts as a mirror (driven as given, no note)
SETTLE_DEG = 0.5                 # "there": every motor within this of its target ...
SETTLE_S = 0.25                  # ... for this long
SETTLE_MAX_S = 3.0               # waiting for "there" ends after this (the hold goes on anyway)
DEFAULT_SPEED = 20.0             # deg/s, the fastest a motor turns in a move (175 deg in ~24 s)
PAIRS = ((0, 1), (2, 3))         # positions in bus.motors: ID0/ID1 = the X pair, ID2/ID3 = the Y pair
HELP = ('Type: id0 id1 id2 id3 (e.g. 30 -30 45 -45) = go there and hold | 0 = straight | Enter = where the motors '
        'are | q = straight, torque off, quit | Ctrl+C = stop right here')


# ------------------------------------------------------------------------------------------------ angles
def parse_angles(text):
    """'30 -30 45 -45', '30, -30, 45, -45', '[ 30. -30.  45. -45.]' (as Python prints a model's answer) -> 4 floats"""
    for ch in '[](),;':
        text = text.replace(ch, ' ')
    parts = text.split()
    try:
        angles = [float(p) for p in parts]
    except ValueError:
        angles = None
    if angles is None or not all(math.isfinite(a) for a in angles):
        raise ValueError('not a number among: {}'.format(' '.join(parts)))
    if len(angles) != 4:
        raise ValueError('need 4 numbers, id0 id1 id2 id3 (got {})'.format(len(angles)))
    return angles


def mirror_pairs(angles, ids, exact=False):
    """angles (+ = cable in) -> (angles to drive, notes). A pair is a mirror when id0 + id1 = 0 (and id2 + id3 = 0):
    one cable wound in by as much as the opposite one is let out - the only kind of pose in the dataset.
    Raises ValueError (and nothing moves) for a pose that cannot be driven."""
    out, notes = [float(a) for a in angles], []
    for i, j in PAIRS:
        a, b = out[i], out[j]
        gap = a + b
        if exact:
            if abs(gap) > EXACT_MAX_DEG:
                raise ValueError('ID{} {:+.1f} and ID{} {:+.1f}: {:.1f} deg from a mirror pair, more than {:.0f} '
                                 '(both cables would pull against each other or both go slack)'.format(
                                     ids[i], a, ids[j], b, abs(gap), EXACT_MAX_DEG))
            continue
        if abs(gap) > MIRROR_MAX_DEG:
            raise ValueError('ID{} {:+.1f} and ID{} {:+.1f} are not a mirror pair (ID{} should be about {:+.1f}): '
                             'a sign mistake?'.format(ids[i], a, ids[j], b, ids[j], -a))
        if abs(gap) > NOTE_DEG:
            middle = (a - b) / 2.0
            out[i], out[j] = middle, -middle
            notes.append('ID{}/ID{} {:+.1f}/{:+.1f} are not a mirror pair -> driving the middle {:+.1f}/{:+.1f}'
                         .format(ids[i], ids[j], a, b, middle, -middle))
    for k, a in enumerate(out):
        if abs(a) > LIMIT_DEG:
            raise ValueError('ID{} {:+.1f} deg is past the cable limit of {:.0f} deg'.format(ids[k], a, LIMIT_DEG))
    return out, notes


def own_zero(m):
    """[the frame of this program] angles from the motor's own 0 = the straight trunk since 10.11 (as in Wizard),
    whole turns ignored: a pose is never more than 175 deg from it. Sets m.home, so m.pos_deg = that angle (+ = in)."""
    half = m.ppr / 2.0
    m.home = m.continuous - (((m.continuous + half) % m.ppr) - half)


def read_angles(bus):
    """where the motors stand now (torque may be off): {id: degrees from the straight trunk, + = cable in}"""
    out = {}
    for m in bus.motors:
        raw = v25.signed(bus.read(m, m.reg['present_pos'], 4), 32)
        out[m.id] = m.wind * v25.wizard_deg(m, raw)
    return out


class LineReader(object):
    """the keyboard, read in its own thread, so the control loop never waits for it"""

    def __init__(self, stream=None):
        self.lines = queue.Queue()
        self.stream = stream or sys.stdin
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while True:
            line = self.stream.readline()
            if not line:                       # end of input (Ctrl+D): straight, torque off, quit
                self.lines.put('q')
                return
            self.lines.put(line)

    def poll(self):
        try:
            return self.lines.get_nowait()
        except queue.Empty:
            return None


# ------------------------------------------------------------------------------------------------ one session
class GoTo(object):
    """torque on -> hold where the trunk stands -> go_to() targets, holding between them -> finish().
    Every tick (1/hz s): ONE Sync Write of the four speeds + ONE Sync Read of the four motors (fastbus), as the rings."""

    def __init__(self, bus, speed=DEFAULT_SPEED, hz=v25.FAST_HZ, kp=1.8, accel=30.0, logs='Logs', wizard=False,
                 exact=False):
        self.bus, self.motors, self.n = bus, bus.motors, len(bus.motors)
        self.ids = [m.id for m in bus.motors]
        self.speed, self.hz, self.kp, self.accel = float(speed), float(hz), float(kp), float(accel)
        self.period = 1.0 / self.hz
        self.logs, self.wizard, self.exact = logs, wizard, exact
        self.link = self.record = None
        self.files = []
        self.ref = [0.0] * self.n          # the reference now (+ = cable in, from the straight trunk)
        self.target = [0.0] * self.n       # where the current target is
        self.move = None                   # (start time, from, to, duration) while moving
        self.k = 0                         # number of the target (0 = the pose at torque on)
        self.phase = 'hold'
        self.targets = []                  # what every target was and how it went (-> _info.json)
        self.rows = self.missing = 0
        self.closed = False
        self.started = False

    # ---------------------------------------------------------------- frames: the log's (+ = in) or Wizard's
    def shown(self, m, angle):
        """an angle of this program (+ = cable in) as the operator types them (Wizard: the other sign)"""
        return m.wind * angle if self.wizard else angle

    def angles_text(self, angles):
        return ', '.join('ID{} {:+.1f}'.format(m.id, self.shown(m, a)) for m, a in zip(self.motors, angles))

    def plan(self, angles):
        """typed angles -> (angles to drive, + = cable in, notes); ValueError when they cannot be driven"""
        if len(angles) == 1 and hasattr(angles[0], '__len__'):
            angles = tuple(angles[0])                     # go_to([30, -30, 45, -45]) as well as go_to(30, -30, ...)
        if len(angles) != self.n:
            raise ValueError('need {} angles, id0 id1 id2 id3 (got {})'.format(self.n, len(angles)))
        angles = [float(a) for a in angles]
        if not all(math.isfinite(a) for a in angles):
            raise ValueError('not a number among the angles')
        if self.wizard:
            angles = [m.wind * a for m, a in zip(self.motors, angles)]
        return mirror_pairs(angles, self.ids, self.exact)

    # ---------------------------------------------------------------- start
    def start(self, before=None):
        """torque on, angles from the straight trunk, fast bus, log; the trunk is held where it stands.
        before: {id: angle} read just before (a frame jump at torque on would show here)"""
        bus = self.bus
        v25.keep_awake()
        bus.prepare(self.speed)
        bus.arm()
        self.started = True
        for m in self.motors:
            own_zero(m)
        now = [m.pos_deg for m in self.motors]
        for m, a in zip(self.motors, now):
            if before is not None and abs(a - before[m.id]) > 5.0:
                raise v25.RobotFault('ID{} reads {:+.1f} deg after torque on, {:+.1f} deg a moment before; stopping'
                                     .format(m.id, a, before[m.id]))
            if abs(a) > LIMIT_DEG + 3.0:
                raise v25.RobotFault('ID{} is at {:+.1f} deg, past the cable limit; stopping'.format(m.id, a))
        self.ref, self.target = list(now), list(now)
        self.phase = 'center' if all(abs(a) < 1.0 for a in now) else 'hold'
        self.link = bus.fast_link('goal_vel')
        for m in self.motors:
            m.last_cmd_dps, m.last_cmd_units, m.err = 0., 0, 0.
        try:
            reply = sorted(self.link.warmup(lambda: [0] * self.n))
        except RuntimeError as e:
            self.link.stop([0] * self.n)
            raise v25.RobotFault('Fast bus: {}. Nothing moved. Send Claude this output.'.format(e))
        print('Fast bus: {:.0f} ticks per second; a reply comes {:.0f} ms after its request.'.format(
            self.hz, 1000.0 * reply[len(reply) // 2] if reply else float('nan')))
        os.makedirs(self.logs, exist_ok=True)
        self.path = os.path.join(self.logs, 'velocity_goto_{}.csv'.format(datetime.now().strftime('%Y%m%d_%H%M%S')))
        settings = types.SimpleNamespace(speed=self.speed, hz=self.hz, release=1.0, kp=self.kp, accel=self.accel,
                                         first_ring=1)
        self.record = v25.RunLog(self.path, 'hobot_goto.py', 'velocity', bus, settings, LIMIT_DEG, 0, 'goto')
        self.record.info.update(version_goto=VERSION, frame='wizard' if self.wizard else 'log (+ = cable in)',
                                exact=self.exact, start_deg=[round(a, 2) for a in now], targets=self.targets)
        f = open(self.path, 'w', newline='')
        fs = open(os.path.splitext(self.path)[0] + '_simple.csv', 'w', newline='')
        self.files = [f, fs]
        self.writer, self.simple = csv.writer(f), csv.writer(fs)
        self.writer.writerow(v25.velocity_headers(bus) + ['id{}_vel_dps'.format(m.id) for m in self.motors])
        self.simple.writerow(v25.simple_header(bus))
        self.targets.append(dict(n=0, what='the pose at torque on', goal_deg=[round(a, 2) for a in now], start_s=0.0))
        self.t0 = time.monotonic()
        self.last = self.next_tick = self.printed = self.last_reply = self.t0
        self.unix0 = time.time()
        print('Holding where the trunk stands: ' + self.angles_text(now))

    # ---------------------------------------------------------------- the loop
    def refs_at(self, el):
        """[(reference, reference speed)] per motor at el s: a smooth move from one pose to the next, then still"""
        if self.move is None:
            return [(r, 0.0) for r in self.ref]
        t0, a, b, T = self.move
        u = v25.clamp((el - t0) / T, 0.0, 1.0)
        e, ed = v25.ease(u), v25.ease_d(u) / T
        refs = [(ai + (bi - ai) * e, (bi - ai) * ed if u < 1.0 else 0.0) for ai, bi in zip(a, b)]
        self.ref = [r for r, _ in refs]
        if u >= 1.0:
            self.move, self.ref = None, list(b)
        return refs

    def tick(self):
        """one tick: the replies that came back -> protections + log rows; the four speeds + state request out"""
        now = time.monotonic()
        if now - self.last > 0.65:
            raise v25.RobotFault('Control loop late {:.3f}s; stopping'.format(now - self.last))
        self.last = now
        el = now - self.t0
        refs = self.refs_at(el)
        self.take(self.link.collect())
        if now - self.last_reply > v25.NO_REPLY_S:
            raise v25.RobotFault('No complete reply from the motors for {:.2f} s{}: stopping'.format(
                now - self.last_reply, ''.join(' (ID{} does not answer)'.format(i) for i in self.link.missing_ids())))
        cmds = []
        for m, (desired, vfeed) in zip(self.motors, refs):
            velocity = vfeed + self.kp * m.err          # the v25 law: reference speed + kp x tracking error
            if abs(m.err) < 0.10 and abs(vfeed) < 0.10:
                velocity = 0
            self.bus.command(m, velocity, self.speed, self.accel, self.period)
            cmds.append((m.last_cmd_dps, m.last_cmd_units))
        radius = max(abs(t) for t in self.target)
        self.link.send([c[1] for c in cmds], (el, self.phase, self.k, radius, refs, cmds))
        if now - self.printed >= 3.0:
            self.printed = now
            for fh in self.files:
                fh.flush()
        self.next_tick += self.period
        remaining = self.next_tick - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        else:
            self.next_tick = time.monotonic()

    def take(self, done):
        """finished requests -> motor state, protections, one log row each (oldest first)"""
        for r in done:
            if len(r.data) < self.n:
                self.missing += 1
                if self.missing >= v25.MAX_MISSING:
                    raise v25.RobotFault('{} replies in a row came back incomplete (lost on the bus): stopping'
                                         .format(self.missing))
                continue
            self.missing = 0
            self.last_reply = r.t
            for m in self.motors:
                if r.errors.get(m.id, 0) & fastbus.ALERT:
                    raise v25.RobotFault('ID{} reports a hardware error (Alert bit in its reply)'.format(m.id))
                self.bus.take_block(m, r.data[m.id], r.t)
            if r.ctx is None:                           # a tick after the end: state only, no row
                continue
            el, label, k, radius, refs, cmds = r.ctx
            t_row = r.t - self.t0
            x = (refs[0][0] - refs[1][0]) / 2.0         # the pair coordinates of the rings: X+ = x, X- = -x
            y = (refs[3][0] - refs[2][0]) / 2.0         # Y+ = y, Y- = -y
            row = [format(self.unix0 + t_row, '.6f'), format(t_row, '.4f'), label, k, format(radius, '.2f'),
                   format(x, '.4f'), format(y, '.4f')]
            for j, (m, (desired, vfeed), (cdps, cunits)) in enumerate(zip(self.motors, refs, cmds)):
                pos = m.pos_deg
                err = desired - pos
                m.err = err
                self.record.add(k, j, err, m.current_ma)
                if abs(pos) > LIMIT_DEG + 6:
                    raise v25.RobotFault('ID{} outside motor travel range: {:.1f}deg'.format(m.id, pos))
                if abs(err) > 17:
                    raise v25.RobotFault('ID{} position tracking error {:.1f}deg'.format(m.id, err))
                if abs(desired) < 1.0 and m.current_ma >= 600:         # as the rings: a pair fighting near zero
                    if m.idle_current_since is None:
                        m.idle_current_since = r.t
                    elif r.t - m.idle_current_since > 1.0 and r.t - m.last_idle_warning > 6.0:
                        print('WARNING: ID{} {} {:.0f}mA at near-zero cable demand; inspect antagonistic cable load'
                              .format(m.id, m.side, m.current_ma))
                        m.last_idle_warning = r.t
                else:
                    m.idle_current_since = None
                row.extend([format(desired, '.4f'), format(pos, '.4f'), format(cdps, '.3f'), cunits,
                            format(m.current_ma, '.1f'), format(v25.pull_ma(m), '.1f'), format(m.voltage, '.1f'),
                            m.temperature])
            row.extend(format(m.vel_dps, '.3f') for m in self.motors)
            self.writer.writerow(row)
            self.simple.writerow(v25.simple_row(self.bus, t_row))
            self.rows += 1

    # ---------------------------------------------------------------- what the operator asks
    def go_to(self, *angles):
        """drive to id0 id1 id2 id3 (go_to(30, -30, 45, -45) or go_to([...])) and return when the trunk is there;
        it stays held there until the next go_to / hold / finish. ValueError (nothing moves) for a bad target.
        Returns the four tracking errors at the end (deg)."""
        goal, notes = self.plan(angles)
        for note in notes:
            print('  ' + note)
        self.k += 1
        start = list(self.ref)
        biggest = max(abs(b - a) for a, b in zip(start, goal))
        duration = max(1.5, 1.5 * biggest / (0.55 * self.speed))   # as the rings: smooth, peak speed 55% of --speed
        asked = angles[0] if len(angles) == 1 and hasattr(angles[0], '__len__') else angles
        entry = dict(n=self.k, asked=[round(float(a), 3) for a in asked],
                     goal_deg=[round(a, 3) for a in goal], start_s=round(time.monotonic() - self.t0, 3))
        self.targets.append(entry)
        self.target = list(goal)
        if biggest >= 0.05:
            print('-> target {}: {}  ({:.0f} s)'.format(self.k, self.angles_text(goal), duration))
            self.move = (time.monotonic() - self.t0, start, list(goal), duration)
            self.phase = 'move'
            while self.move is not None:
                self.tick()
        else:
            print('-> target {}: {}  (there already)'.format(self.k, self.angles_text(goal)))
        self.phase = 'hold'
        end = time.monotonic() + SETTLE_MAX_S
        good_since = None
        while True:
            self.tick()
            now = time.monotonic()
            if all(abs(m.err) < SETTLE_DEG for m in self.motors):
                good_since = now if good_since is None else good_since
                if now - good_since >= SETTLE_S:
                    break
            else:
                good_since = None
            if now >= end:
                break
        errors = [m.err for m in self.motors]
        entry.update(there_s=round(time.monotonic() - self.t0, 3), error_deg=[round(e, 3) for e in errors],
                     settled=all(abs(e) < SETTLE_DEG for e in errors))
        print('   there: {}. Holding.'.format(', '.join('ID{} {:+.2f} (error {:+.2f})'.format(
            m.id, self.shown(m, m.pos_deg), m.wind * e if self.wizard else e) for m, e in zip(self.motors, errors))))
        if not entry['settled']:
            print('   NOTE: not within {:.1f} deg after {:.0f} s; still holding the target.'.format(SETTLE_DEG,
                                                                                                 SETTLE_MAX_S))
        return errors

    def hold(self, seconds):
        """stay where the trunk is for `seconds` (the motors are held, the log goes on)"""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.tick()

    def wait_line(self, source):
        """hold until the operator has typed a line (source.poll() -> str or None)"""
        while True:
            line = source.poll()
            if line is not None:
                return line
            self.tick()

    def where_text(self):
        lines = []
        for m, goal in zip(self.motors, self.target):
            now = m.pos_deg
            other = 'log {:+7.2f}'.format(now) if self.wizard else 'Wizard {:+7.2f}'.format(m.wind * now)
            lines.append('  ID{} {:<2}  now {:+7.2f} ({})  target {:+7.2f}  error {:+5.2f}  current {:4.0f} mA  '
                         'pull {:+5.0f} mA  {:.1f} V  {} C'.format(
                             m.id, m.side, self.shown(m, now), other, self.shown(m, goal),
                             self.shown(m, goal) - self.shown(m, now), m.current_ma, v25.pull_ma(m), m.voltage,
                             m.temperature))
        return '\n'.join(lines)

    # ---------------------------------------------------------------- end
    def _close_files(self):
        for fh in self.files:
            try:
                fh.close()
            except Exception:
                pass
        self.files = []

    def summary(self):
        lines = ['Targets ({}): worst tracking error (deg) / highest current (mA):'.format(
            'Wizard degrees' if self.wizard else '+ = cable in')]
        per = self.record.per_ring if self.record else {}
        for t in self.targets:
            r = per.get(t['n'])
            if r is None:
                continue
            goal = ' '.join('{:+.1f}'.format(self.shown(m, a)) for m, a in zip(self.motors, t['goal_deg']))
            lines.append('  {:>3}  [{}]  '.format(t['n'], goal) + '  '.join(
                'ID{} {:.2f}/{:.0f}'.format(m.id, e, a) for m, e, a in zip(self.motors, r['err'], r['mA'])))
        return '\n'.join(lines)

    def finish(self, to_zero=True):
        """the normal end: (straight first,) speeds to zero, last replies logged; torque stays on until bus.close()"""
        if self.closed or not self.started or self.link is None:
            return
        if to_zero:
            self.go_to([0.0] * self.n)
        for m in self.motors:
            m.last_cmd_dps, m.last_cmd_units = 0., 0
        t_stop = time.monotonic() + 0.25
        while time.monotonic() < t_stop:
            self.take(self.link.collect())
            self.link.send([0] * self.n, None)
            time.sleep(self.period)
        self.take(self.link.drain(0.1))
        self.link.close()
        self.closed = True
        self._close_files()
        for m in self.motors:
            self.bus.get_position(m)
        error = max(abs(m.pos_deg - r) for m, r in zip(self.motors, self.ref))
        seconds = time.monotonic() - self.t0
        self.record.info.update(rows=self.rows, bus=self.link.stats(seconds))
        print(self.summary())
        print('Rows: {} in {:.0f} s. Fast bus: {}'.format(self.rows, seconds, self.link.report(seconds)))
        if error > 3:
            self.record.finish('FAULT', 'ended {:.2f} deg from the last target'.format(error))
            raise v25.RobotFault('The session ended {:.2f} deg from its last target. Log: {}'.format(error, self.path))
        self.record.finish('COMPLETE', 'ended {:.2f} deg from the last target'.format(error))
        print('COMPLETE: {} target(s); ended {:.2f} deg from the last one ({}). Log: {}'.format(
            len(self.targets) - 1, error, 'straight' if to_zero else 'not straightened', self.path))
        print('Graphs: python3 plot_run.py {}'.format(self.path))

    def abort(self, result, message):
        """a fault or Ctrl+C: zero speed to all four at once; the log says why. bus.close() then turns torque off."""
        if self.closed:
            return
        self.closed = True
        if self.link is not None:
            try:
                self.link.stop([0] * self.n)
            except Exception:
                pass
        self._close_files()
        if self.record is not None:
            seconds = time.monotonic() - self.t0
            self.record.info.update(rows=self.rows, bus=self.link.stats(seconds))
            self.record.finish(result, message)
            print(self.summary())
            print('Log: {}'.format(self.path))

    # ---------------------------------------------------------------- with hobot_goto.connect() as robot:
    def __enter__(self):
        return self

    def __exit__(self, kind, exc, tb):
        if kind is None:
            self.close(to_zero=True)
        else:
            try:
                self.abort('STOP' if issubclass(kind, KeyboardInterrupt) else 'FAULT', str(exc))
            finally:
                self.bus.close()
        return False

    def close(self, to_zero=True):
        """the end of a session opened with connect(): (straight first,) then torque off and the port closed"""
        try:
            self.finish(to_zero)
        except BaseException as e:
            self.abort('STOP' if isinstance(e, KeyboardInterrupt) else 'FAULT', str(e))
            raise
        finally:
            self.bus.close()


# ------------------------------------------------------------------------------------------------ opening
def open_robot(bus, settings, first=None):
    """motors checked, angles read (torque stays OFF) -> (GoTo, angles now). A first target (as typed) is checked
    here, before anything moves: ValueError when it cannot be driven."""
    print(VERSION)
    bus.probe()
    bus.refuse_strong()
    bus.refuse_unknown_wind()
    bus.check_fast(types.SimpleNamespace(slow=False))
    robot = GoTo(bus, speed=settings.speed, hz=settings.hz, kp=settings.kp, accel=settings.accel, logs=settings.logs,
                 wizard=settings.wizard, exact=settings.exact)
    before = read_angles(bus)
    print('Motors now ({}): '.format('Dynamixel Wizard degrees' if robot.wizard else '+ = cable wound in, as in the '
                                     'logs; Wizard shows the other sign') +
          ', '.join('ID{} {} {:+.1f}'.format(m.id, m.side, robot.shown(m, before[m.id])) for m in bus.motors))
    far = [m for m in bus.motors if abs(before[m.id]) > LIMIT_DEG + 3.0]
    if far:
        raise v25.RobotFault('ID{} is at {:+.1f} deg, past the cable limit of {:.0f}: straighten the trunk by hand '
                             '(torque off) first. Nothing moved.'.format(far[0].id, before[far[0].id], LIMIT_DEG))
    if first is not None:
        goal, _ = robot.plan(first)            # go_to() plans it again (and prints its notes) when it drives it
        print('First target: ' + robot.angles_text(goal))
    return robot, before


def ask_go():
    return input('Torque on holds the trunk where it stands. Power cutoff accessible? Type GO: ').strip() == 'GO'


def connect(port=v25.PORT, speed=DEFAULT_SPEED, wizard=False, exact=False, logs='Logs', hz=v25.FAST_HZ, kp=1.8,
            accel=30.0):
    """for your own Python program: opens the U2D2, checks the motors, asks GO, switches the torque on and holds the
    trunk where it stands. Use it as  with hobot_goto.connect() as robot: robot.go_to(...)  (see the top)."""
    settings = types.SimpleNamespace(speed=speed, hz=hz, kp=kp, accel=accel, logs=logs, wizard=wizard, exact=exact)

    def bad(text):
        raise ValueError(text)
    check_settings(settings, bad)
    bus = v25.Bus(port)
    robot = None
    try:
        robot, before = open_robot(bus, settings)
        if not ask_go():
            raise v25.RobotFault('Cancelled: the torque stays off')
        robot.start(before)
        return robot
    except BaseException as exc:
        if robot is not None and robot.started:
            robot.abort('STOP' if isinstance(exc, KeyboardInterrupt) else 'FAULT', str(exc))
        bus.close()
        raise


def check_settings(a, fail):
    """fail(text) must raise"""
    if not 3 <= a.speed <= 40:
        fail('speed 3..40 deg/s')
    if not 20 <= a.hz <= 140:
        fail('hz 20..140')
    if not 0.3 <= a.kp <= 4 or not 5 <= a.accel <= 70:
        fail('kp 0.3..4 and accel 5..70')


def interactive(robot, lines):
    """the prompt: a line in -> a target, a status or the end; the trunk is held all the time"""
    print(HELP)
    while True:
        sys.stdout.write('> ')
        sys.stdout.flush()
        cmd = robot.wait_line(lines).strip()
        low = cmd.lower()
        if low in ('q', 'quit', 'exit'):
            robot.finish(to_zero=True)
            return
        if low == '':
            print(robot.where_text())
            continue
        if low in ('h', 'help', '?'):
            print(HELP)
            continue
        if low in ('0', 'zero', 'straight'):
            angles = [0.0] * robot.n
        else:
            try:
                angles = parse_angles(cmd)
            except ValueError as e:
                print('  {}. {}'.format(e, HELP))
                continue
        try:
            robot.go_to(angles)
        except ValueError as e:
            print('  NOT MOVING: {}'.format(e))


def main(argv=None, lines=None):
    ap = argparse.ArgumentParser(description='go to four motor angles and hold them there until the next command '
                                             '(velocity mode, fast bus, the protections of hobot.py)')
    ap.add_argument('angles', nargs='*', type=float, help='id0 id1 id2 id3: go there first (else type them later)')
    ap.add_argument('--port', default=v25.PORT)
    ap.add_argument('--speed', type=float, default=DEFAULT_SPEED,
                    help='fastest motor speed in a move, deg/s (3..40, default {:.0f})'.format(DEFAULT_SPEED))
    ap.add_argument('--wizard', action='store_true', help='angles as Dynamixel Wizard shows them (the other sign)')
    ap.add_argument('--exact', action='store_true',
                    help='drive the angles as given (a pair at most {:.0f} deg from a mirror), not the middle'.format(
                        EXACT_MAX_DEG))
    ap.add_argument('--hz', type=float, default=v25.FAST_HZ, help='ticks (and log rows) per second, 20..140')
    ap.add_argument('--kp', type=float, default=1.8, help='position error to speed gain (1/s)')
    ap.add_argument('--accel', type=float, default=30., help='speed slew limit deg/s^2')
    ap.add_argument('--logs', default='Logs')
    a = ap.parse_args(argv)
    check_settings(a, ap.error)
    if a.angles and len(a.angles) != 4:
        ap.error('give 4 angles, id0 id1 id2 id3 (or none and type them later)')
    bus = robot = None
    try:
        bus = v25.Bus(a.port)
        print('REAL U2D2:', a.port, 'at', v25.BAUD, 'baud')
        try:
            robot, before = open_robot(bus, a, a.angles or None)
        except ValueError as e:
            print('NOT MOVING: {}. Nothing moved, the torque stays off.'.format(e))
            return 2
        if not ask_go():
            print('Cancelled. The torque stays off.')
            return 0
        robot.start(before)
        if a.angles:
            robot.go_to(a.angles)              # as typed: go_to() plans it (pairs, --wizard) like a typed line
        interactive(robot, lines if lines is not None else LineReader())
        return 0
    except (KeyboardInterrupt, EOFError):
        if robot is None or not robot.started:
            print('\nCancelled. The torque stays off.')
            return 130
        print('\nOperator STOP: zero speed, torque off. The trunk stays as it is (the gears hold it); next time '
              'type 0 here to straighten it.')
        robot.abort('STOP', 'Ctrl+C')
        return 130
    except Exception as exc:
        print('FAULT:', exc, file=sys.stderr)
        if robot is not None:
            robot.abort('FAULT', str(exc))
            if robot.started:
                print('The trunk may be bent now: start hobot_goto.py again and type 0 to straighten it.',
                      file=sys.stderr)
        print('If motor stop is not acknowledged, CUT 24V POWER physically.', file=sys.stderr)
        return 1
    finally:
        if bus is not None:
            bus.close()


if __name__ == '__main__':
    sys.exit(main())
