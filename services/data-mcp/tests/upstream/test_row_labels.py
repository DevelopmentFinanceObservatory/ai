"""`read_row_labels` over a version's CSV file."""

from __future__ import annotations

import httpx2
from common.materialisation.frame_ref import FrameRef
from common.service.call_limit import CallDeadline
from data_mcp.settings import Settings
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.row_labels import read_row_labels
from testkit.stub_transport import StubTransport

_APIS = "http://apis.test"
_VERSION = FrameRef(spec_id=f"spec_{'1' * 32}", content_version=f"cv_{'2' * 32}")
_CSV = (
    "stat_var,stat_var_crsPurpose,time_period,value,stat_var_crsPurpose_label\r\n"
    'spec_1,CRSPurposeCode110,2015,1.5,"education, not split further (CRS Purpose)"\r\n'
    'spec_1,CRSPurposeCode110,2016,2.5,"education, not split further (CRS Purpose)"\r\n'
    "spec_1,CRSPurposeCode112,2015,3.5,basic education (CRS Purpose)\r\n"
    "spec_1,CRSPurposeCode999,2015,4.5,\r\n"
)


async def test_the_rows_label_each_code_they_name() -> None:
    def redirect(request: httpx2.Request) -> httpx2.Response:
        assert request.url.params["format"] == "csv"
        return httpx2.Response(302, headers={"Location": "https://storage.test/data.csv"})

    labels = await read_row_labels(
        _VERSION,
        columns={"stat_var_crsPurpose", "donor"},
        deadline=CallDeadline.after(5),
        client=UpstreamClient(
            settings=Settings(dfo_apis_url=_APIS), transport=StubTransport(redirect, apis=_APIS)
        ),
        storage=StubTransport(lambda _: httpx2.Response(200, content=_CSV.encode()), apis=None),
    )

    assert labels == {
        ("stat_var_crsPurpose", "CRSPurposeCode110"): "education, not split further (CRS Purpose)",
        ("stat_var_crsPurpose", "CRSPurposeCode112"): "basic education (CRS Purpose)",
    }
