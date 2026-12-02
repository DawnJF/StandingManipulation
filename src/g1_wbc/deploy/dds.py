"""G1 DDS topic profiles and loopback transport, with lazy SDK imports."""
from dataclasses import dataclass
import socket
import time


G1_29_MODE = 5
PR_MODE = 0


def loopback_name():
    """环回网卡名：Linux 是 lo，macOS 是 lo0。"""
    names = {name for _, name in socket.if_nameindex()}
    for candidate in ("lo", "lo0"):
        if candidate in names:
            return candidate
    return "lo"


@dataclass(frozen=True)
class DdsProfile:
    target: str
    net: str
    domain: int = 0

    def __post_init__(self):
        if self.target not in ("sim", "g1"):
            raise ValueError("目标必须是 sim 或 g1")
        if not 0 <= self.domain <= 232:
            raise ValueError("DDS domain 必须为 0–232")
        if self.net == "lo":
            object.__setattr__(self, "net", loopback_name())
        if self.net not in {name for _, name in socket.if_nameindex()}:
            raise ValueError(f"找不到网卡 {self.net!r}")
        if (self.net == loopback_name()) != (self.target == "sim"):
            raise ValueError("仿真只绑定环回网卡，真机须指定连接机器人网线的网卡")

    @property
    def prefix(self):
        return "mujoco/rt" if self.target == "sim" else "rt"

    @property
    def lowcmd(self):
        return f"{self.prefix}/lowcmd"

    @property
    def lowstate(self):
        return f"{self.prefix}/lowstate"


class LoopbackDDS:
    """Loopback-only DDS. Unicast discovery works even if lo has no multicast."""

    def __init__(self, domain):
        from cyclonedds.domain import Domain, DomainParticipant
        from cyclonedds.qos import Policy, Qos

        xml = f"""<CycloneDDS><Domain Id="any">
          <General><Interfaces><NetworkInterface name="{loopback_name()}"/></Interfaces>
            <AllowMulticast>false</AllowMulticast></General>
          <Discovery><ParticipantIndex>auto</ParticipantIndex>
            <Peers><Peer Address="127.0.0.1"/></Peers></Discovery>
        </Domain></CycloneDDS>"""
        self.domain = Domain(domain, xml)
        self.participant = DomainParticipant(domain)
        self.qos = Qos(Policy.History.KeepLast(1), Policy.Reliability.BestEffort)

    def reader(self, name, message_type, listener=None):
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic

        topic = Topic(self.participant, name, message_type)
        return DataReader(self.participant, topic, qos=self.qos, listener=listener)

    def writer(self, name, message_type, listener=None):
        from cyclonedds.pub import DataWriter
        from cyclonedds.topic import Topic

        topic = Topic(self.participant, name, message_type)
        return DataWriter(self.participant, topic, qos=self.qos, listener=listener)

    def close(self):
        self.participant = None
        self.domain = None


def wait_tick(deadline, dt):
    """Pace with a monotonic clock and skip missed deadlines."""
    deadline += dt
    remaining = deadline - time.perf_counter()
    if remaining > 0:
        time.sleep(remaining)
        return deadline
    return time.perf_counter()
