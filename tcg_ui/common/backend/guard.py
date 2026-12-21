"""本机对战共用的版本与席位请求校验"""

from collections.abc import Mapping


class StaleRevision(ValueError):
    """请求没有携带当前会话版本"""


class SeatDenied(ValueError):
    """提交者未持有指定席位"""


def require_revision(body: Mapping[str, object], revision: int) -> None:
    """检查写入是否基于当前版本

    Args:
        body: 已解析的请求体。
        revision: 服务端在会话锁内取得的当前版本。

    Raises:
        StaleRevision: 版本缺失、类型不符或已经过期。
    """
    value = body.get("revision")
    if type(value) is not int or value < 0 or value != revision:
        raise StaleRevision("会话版本已变化，请刷新后重新选择")


def require_seat(body: Mapping[str, object], viewer: int) -> None:
    """校验请求席位与授权投影是否一致

    Args:
        body: 已解析的请求体。
        viewer: 服务端根据持有凭据或交接状态确认的席位。

    Raises:
        SeatDenied: 未指明席位、类型不符或席位未经授权。
    """
    value = body.get("seat")
    if type(value) is not int or value < 0 or value != viewer:
        raise SeatDenied("当前席位无权执行此操作")
