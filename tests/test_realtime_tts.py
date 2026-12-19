import asyncio
import base64
import json
from types import SimpleNamespace as NS

import httpx2
import pytest
import websockets.exceptions

from ohbotchat.config import REALTIME_VOICES, VOICES, Config, ConfigError, load_config, voices
from ohbotchat.doctor import run_doctor
from ohbotchat.engine import EngineError
from ohbotchat.engine_chain import ChainEngine, normalise, similarity
from ohbotchat.events import EventBus
from ohbotchat.robot import NullDriver

TEXT = "Słoń ma długą trąbę i duże uszy, a waży tyle co samochód."
PCM = b"\x01\x00\x02\x00"


def audio(chunk=PCM):
    return NS(type="response.output_audio.delta", delta=base64.b64encode(chunk).decode())


def transcript(t):
    return NS(type="response.output_audio_transcript.done", transcript=t)


def done(status="completed", reason=None, error=None):
    return NS(type="response.done", response=NS(status=status, status_details=NS(reason=reason, error=error)))


def error(kind, code="x"):
    return NS(type="error", error=NS(type=kind, code=code, message="m"))


def spoken(t=TEXT):
    return [audio(), audio(), transcript(t), done()]


class FakeConn:
    def __init__(self, events, client):
        self.events, self.client = events, client
        self.session = NS(update=self._session)
        self.response = NS(create=self._response)

    async def _session(self, session):
        self.client.sessions.append(session)

    async def _response(self, response):
        self.client.responses.append(response)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def __aiter__(self):
        for e in self.events:
            if isinstance(e, BaseException):
                raise e
            if e == "hang":
                await asyncio.sleep(10)
            yield e


class FakeClient:
    """`scripts`: one list of server events per connection, in order."""

    def __init__(self, *scripts, flagged=False):
        self.scripts, self.flagged = list(scripts), flagged
        self.connects, self.sessions, self.responses, self.moderated = [], [], [], []
        self.realtime = NS(connect=self._connect)
        self.moderations = NS(create=self._mod)
        self.audio = NS(speech=NS(create=self._speech))

    def _connect(self, **kw):
        self.connects.append(kw)
        return FakeConn(self.scripts.pop(0), self)

    async def _mod(self, **kw):
        self.moderated.append(kw["input"])
        return NS(results=[NS(flagged=self.flagged)])

    async def _speech(self, **kw):
        self.speech = kw
        return NS(content=b"old")


def make(client, model="gpt-realtime-2.1-mini", **openai):
    cfg = Config()
    cfg.openai.tts_model = model
    for k, v in openai.items():
        setattr(cfg.openai, k, v)
    bus = EventBus()
    return ChainEngine(client, cfg, bus), bus


async def test_exact_match_plays_the_concatenated_audio_without_moderation():
    client = FakeClient(spoken())
    eng, _ = make(client)
    assert await eng.synthesize(TEXT, voice="cedar") == PCM * 2
    assert client.moderated == []
    assert client.connects == [{"model": "gpt-realtime-2.1-mini", "max_retries": 0}]
    session = client.sessions[0]
    assert session["output_modalities"] == ["audio"]
    assert session["audio"]["output"] == {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "cedar"}
    r = client.responses[0]
    assert (r["conversation"], r["tool_choice"]) == ("none", "none")
    assert "word for word" in r["instructions"] and "Polish" in r["instructions"]
    sent = json.loads(r["input"][0]["content"][0]["text"])
    assert sent == {"require_repeat_verbatim": True, "text": TEXT}


async def test_punctuation_and_case_differences_still_count_as_exact():
    client = FakeClient(spoken(TEXT.upper().replace(",", "")))
    assert await make(client)[0].synthesize(TEXT) == PCM * 2
    assert client.moderated == []


async def test_near_match_plays_after_its_transcript_passes_moderation():
    near = "Oczywiście, " + TEXT
    client = FakeClient(spoken(near))
    eng, bus = make(client)
    q = bus.subscribe()
    assert await eng.synthesize(TEXT) == PCM * 2
    assert client.moderated == [near]
    names = [q.get_nowait().data["name"] for _ in range(q.qsize())]
    assert "moderation_tts" in names


async def test_near_match_with_flagged_transcript_is_moderated():
    client = FakeClient(spoken("Oczywiście, " + TEXT), flagged=True)
    with pytest.raises(EngineError) as e:
        await make(client)[0].synthesize(TEXT)
    assert e.value.kind == "moderated"


@pytest.mark.parametrize("said", ["", "   ", "Nie wiem, zapytaj mamę o słonie, ona wie wszystko o zwierzętach."])
async def test_empty_or_distant_transcript_is_rejected_without_moderation(said, caplog):
    client = FakeClient(spoken(said))
    with pytest.raises(EngineError) as e:
        await make(client)[0].synthesize(TEXT)
    assert e.value.kind == "moderated"
    assert client.moderated == []
    assert "rejected" in caplog.text


async def test_threshold_comes_from_config():
    client = FakeClient(spoken("Oczywiście, " + TEXT))
    with pytest.raises(EngineError):
        await make(client, tts_min_similarity=1.0)[0].synthesize(TEXT)


async def test_server_error_is_retried_once_then_other():
    client = FakeClient([error("server_error")], spoken())
    assert await make(client)[0].synthesize(TEXT) == PCM * 2
    assert len(client.connects) == 2

    client = FakeClient([error("server_error")], [done("failed", error=NS(type="server_error", code=None, message=""))])
    with pytest.raises(EngineError) as e:
        await make(client)[0].synthesize(TEXT)
    assert e.value.kind == "other" and "tts" in str(e.value)
    assert len(client.connects) == 2


async def test_invalid_request_is_not_retried():
    client = FakeClient([error("invalid_request_error")], spoken())
    with pytest.raises(EngineError) as e:
        await make(client)[0].synthesize(TEXT)
    assert e.value.kind == "other"
    assert len(client.connects) == 1


async def test_content_filter_is_moderated():
    client = FakeClient([audio(), done("incomplete", reason="content_filter")])
    with pytest.raises(EngineError) as e:
        await make(client)[0].synthesize(TEXT)
    assert e.value.kind == "moderated"


async def test_cut_off_response_is_an_error_not_partial_audio():
    client = FakeClient([audio(), done("incomplete", reason="max_output_tokens")])
    with pytest.raises(EngineError) as e:
        await make(client)[0].synthesize(TEXT)
    assert e.value.kind == "other"


async def test_timeout_is_network():
    client = FakeClient([audio(), "hang"])
    with pytest.raises(EngineError) as e:
        await make(client, timeout_s=0.05)[0].synthesize(TEXT)
    assert e.value.kind == "network"


async def test_socket_closed_before_response_done_raises():
    client = FakeClient([audio(), transcript(TEXT)])
    with pytest.raises(EngineError) as e:
        await make(client)[0].synthesize(TEXT)
    assert e.value.kind == "network"

    client = FakeClient([audio(), websockets.exceptions.ConnectionClosedError(None, None)])
    with pytest.raises(EngineError) as e:
        await make(client)[0].synthesize(TEXT)
    assert e.value.kind == "network"


async def test_rejected_handshake_is_auth():
    class Refused(FakeConn):
        async def __aenter__(self):
            raise websockets.exceptions.InvalidStatus(NS(status_code=401))

    client = FakeClient()
    client.realtime.connect = lambda **kw: Refused([], client)
    with pytest.raises(EngineError) as e:
        await make(client)[0].synthesize(TEXT)
    assert e.value.kind == "auth"


async def test_other_model_names_keep_the_speech_endpoint():
    client = FakeClient()
    eng, _ = make(client, model="gpt-4o-mini-tts")
    assert await eng.synthesize(TEXT) == b"old"
    assert client.connects == [] and client.speech["model"] == "gpt-4o-mini-tts"


@pytest.mark.parametrize(
    "a, b, same",
    [
        ("Hmm…", "hmm", True),
        ("Cześć, Ohbot!", "cześć ohbot", True),
        ("Łaska", "laska", False),  # diacritics stay: different words
        ("Mam 3 lata.", "Mam trzy lata.", False),
    ],
)
def test_normalise(a, b, same):
    assert (normalise(a) == normalise(b)) is same


def test_similarity_bounds():
    assert similarity(TEXT, TEXT) == 1.0
    assert 0.9 <= similarity(TEXT, "Oczywiście, " + TEXT) < 1.0
    assert similarity(TEXT, TEXT + " A teraz opowiem ci o tygrysach z dżungli.") < 0.9


def test_voice_lists_per_path():
    assert voices("gpt-4o-mini-tts") == VOICES
    assert voices("gpt-realtime-2.1-mini") == REALTIME_VOICES
    assert {"fable", "nova", "onyx"}.isdisjoint(REALTIME_VOICES)
    assert {"marin", "cedar"} <= set(REALTIME_VOICES)


def _write(tmp_path, body):
    (tmp_path / "config.toml").write_text(body, encoding="utf-8")
    return tmp_path


def test_config_rejects_a_voice_the_realtime_model_lacks(tmp_path):
    root = _write(tmp_path, '[openai]\ntts_model = "gpt-realtime-2.1-mini"\ntts_voice = "onyx"\n')
    with pytest.raises(ConfigError, match="onyx"):
        load_config(root, env={})
    root = _write(tmp_path, '[openai]\ntts_model = "gpt-realtime-2.1-mini"\ntts_voice = "cedar"\n')
    assert load_config(root, env={}).openai.tts_model == "gpt-realtime-2.1-mini"


def test_config_rejects_similarity_out_of_range(tmp_path):
    with pytest.raises(ConfigError, match="tts_min_similarity"):
        load_config(_write(tmp_path, "[openai]\ntts_min_similarity = 0.2\n"), env={})


class DoctorClient(FakeClient):
    def __init__(self, *scripts):
        super().__init__(*scripts)
        c = Config().openai
        self.models = NS(list=self._list)
        self.chat = NS(completions=NS(create=self._chat))
        self.ids = [c.stt_model, c.chat_model, c.moderation_model]  # realtime model not listed

    async def _list(self, **kw):
        ids = self.ids

        class Page:
            def __aiter__(self):
                async def gen():
                    for i in ids:
                        yield NS(id=i)

                return gen()

        return Page()

    async def _chat(self, **kw):
        return NS(choices=[NS(message=NS(content="ok"))])


async def _doctor(client):
    cfg = Config()
    cfg.api_key = "sk-test"
    cfg.openai.tts_model = "gpt-realtime-2.1-mini"

    class Speaker:
        async def play(self, pcm, rate=24000, on_frame=None):
            return True

    res = await run_doctor(
        cfg, client=client, driver=NullDriver(), speaker=Speaker(), mic=lambda i: (["m"], None), camera=lambda c: (True, "ok")
    )
    return {r.name: r for r in res}


async def test_doctor_checks_realtime_voice_and_skips_it_in_the_model_list():
    res = await _doctor(DoctorClient(spoken("Cześć, jestem Ohbot.")))
    assert res["Modele z config.toml"].ok is True
    assert res["Głos (Realtime)"].ok is True


async def test_doctor_reports_failed_verification():
    res = await _doctor(DoctorClient(spoken("Dzień dobry, w czym mogę pomóc?")))
    assert res["Głos (Realtime)"].ok is False
    assert "weryfikacji" in res["Głos (Realtime)"].detail
