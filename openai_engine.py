# openai_engine.py
import re
from typing import Any, Dict, List, Optional, Tuple

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


class OpenAIEngineError(RuntimeError):
    pass


class OpenAIEngine:
    """
    Wrapper for OpenAI Responses API:
    - streaming tokens (SSE)
    - optional web_search tool
    - moderation (fail-open)
    - optional clickable web citations when annotations are available

    Notes:
    - DO NOT pass tools=None (some providers / validators reject null); either pass a list or omit the param.
    """

    def __init__(self, api_key: str, model: str = "gpt-5", base_url: str = ""):
        if OpenAI is None:
            raise OpenAIEngineError("Missing dependency 'openai'. Install it: pip install openai")

        api_key = (api_key or "").strip()
        if not api_key:
            raise OpenAIEngineError("Missing OpenAI API key.")

        self.model = (model or "").strip() or "gpt-5"
        self.base_url = (base_url or "").strip()

        if self.base_url:
            self.client = OpenAI(api_key=api_key, base_url=self.base_url)
        else:
            self.client = OpenAI(api_key=api_key)

    # ---------------- Moderation ----------------

    def check_allowed(self, user_text: str) -> Tuple[bool, str]:
        """
        Returns (allowed, reason).
        If moderation call fails, we allow (fail-open) to avoid breaking UX.
        """
        t = (user_text or "").strip()
        if not t:
            return True, ""

        try:
            resp = self.client.moderations.create(
                model="omni-moderation-latest",
                input=t
            )
            # SDK returns pydantic-like objects; keep robust
            res0 = None
            try:
                res0 = resp.results[0]
            except Exception:
                try:
                    res0 = resp["results"][0]
                except Exception:
                    res0 = None

            flagged = False
            if res0 is not None:
                try:
                    flagged = bool(res0.flagged)
                except Exception:
                    try:
                        flagged = bool(res0.get("flagged"))
                    except Exception:
                        flagged = False

            if flagged:
                return False, "La richiesta è stata classificata come non consentita dalle policy di sicurezza."
            return True, ""
        except Exception:
            # fail-open
            return True, ""

    # ---------------- Streaming response ----------------

    def stream_response(
        self,
        instructions: str,
        messages: List[Dict[str, str]],
        enable_web_search: bool,
        max_output_tokens: int,
        on_token,
    ) -> Dict[str, Any]:
        """
        Streams tokens via Responses API and returns:
          {
            "text": final_text,
            "web_sources_md": optional markdown sources list (when available)
          }
        """
        if on_token is None:
            def on_token(_t):  # noqa
                return

        # Build request kwargs (IMPORTANT: omit tools/include when not used)
        req: Dict[str, Any] = {
            "model": self.model,
            "instructions": (instructions or ""),
            "input": messages,
            "max_output_tokens": int(max_output_tokens),
        }

        if enable_web_search:
            # web_search tool is enabled via tools=[{"type":"web_search"}]
            # include lets us retrieve sources in the final response object (when supported)
            req["tools"] = [{"type": "web_search"}]
            req["tool_choice"] = "auto"
            req["include"] = ["web_search_call.action.sources"]

        full_text_parts: List[str] = []
        web_sources_md = ""

        # Prefer context-manager streaming helper if available (lets us fetch final response reliably)
        stream_helper = None
        try:
            stream_helper = getattr(self.client.responses, "stream", None)
        except Exception:
            stream_helper = None

        try:
            if callable(stream_helper):
                # Newer helper API
                with self.client.responses.stream(**req) as stream:
                    for event in stream:
                        et = getattr(event, "type", None) or (event.get("type") if isinstance(event, dict) else None)

                        if et == "response.output_text.delta":
                            delta = getattr(event, "delta", None) or (event.get("delta") if isinstance(event, dict) else "")
                            if delta:
                                full_text_parts.append(delta)
                                on_token(delta)
                        elif et == "error":
                            err = getattr(event, "error", None) or (event.get("error") if isinstance(event, dict) else None)
                            msg = f"\n⚠️ OpenAI error: {err}\n"
                            full_text_parts.append(msg)
                            on_token(msg)

                    final = stream.get_final_response()
            else:
                # Fallback: responses.create(stream=True) iterator
                req2 = dict(req)
                req2["stream"] = True

                stream = self.client.responses.create(**req2)  # yields SSE events
                for event in stream:
                    et = getattr(event, "type", None) or (event.get("type") if isinstance(event, dict) else None)

                    if et == "response.output_text.delta":
                        delta = getattr(event, "delta", None) or (event.get("delta") if isinstance(event, dict) else "")
                        if delta:
                            full_text_parts.append(delta)
                            on_token(delta)
                    elif et == "error":
                        err = getattr(event, "error", None) or (event.get("error") if isinstance(event, dict) else None)
                        msg = f"\n⚠️ OpenAI error: {err}\n"
                        full_text_parts.append(msg)
                        on_token(msg)

                # If the iterator exposes a final response getter, use it; otherwise we return just streamed text.
                final = None
                try:
                    if hasattr(stream, "get_final_response"):
                        final = stream.get_final_response()
                except Exception:
                    final = None

            final_text = "".join(full_text_parts)

            # If we have a final response object, extract annotations + sources (optional)
            if final is not None:
                text2, annotations, sources = self._extract_text_annotations_sources(final)
                # Prefer text from final response if it exists (some SDKs buffer it)
                if text2:
                    final_text = text2

                if annotations:
                    final_text = self._apply_clickable_citations(final_text, annotations)

                if enable_web_search:
                    web_sources_md = self._format_web_sources_md(sources)

            return {"text": final_text, "web_sources_md": web_sources_md}

        except Exception as e:
            raise OpenAIEngineError(str(e))

    # ---------------- Parsing helpers ----------------

    def _extract_text_annotations_sources(
        self, response_obj
    ) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Response output contains:
        - message item with content[*].text and content[*].annotations
        - web_search_call.action.sources (if include requested and supported)
        """
        output = None
        try:
            output = response_obj.output
        except Exception:
            try:
                output = response_obj.get("output")
            except Exception:
                output = None

        text = ""
        annotations: List[Dict[str, Any]] = []
        sources: List[Dict[str, Any]] = []

        if isinstance(output, list):
            for item in output:
                itype = getattr(item, "type", None) or (item.get("type") if isinstance(item, dict) else None)

                if itype == "message":
                    content = getattr(item, "content", None) or (item.get("content") if isinstance(item, dict) else None)
                    if isinstance(content, list):
                        # Find first output_text/text part
                        for part in content:
                            ptype = getattr(part, "type", None) or (part.get("type") if isinstance(part, dict) else None)
                            if ptype in ("output_text", "text"):
                                t = getattr(part, "text", None) or (part.get("text") if isinstance(part, dict) else "")
                                if t:
                                    text = t
                                ann = getattr(part, "annotations", None) or (part.get("annotations") if isinstance(part, dict) else [])
                                if ann:
                                    annotations = ann
                                break

                if itype == "web_search_call":
                    action = getattr(item, "action", None) or (item.get("action") if isinstance(item, dict) else None)
                    if action:
                        src = getattr(action, "sources", None) or (action.get("sources") if isinstance(action, dict) else None)
                        if isinstance(src, list):
                            sources.extend(src)

        # fallback text if SDK exposes output_text
        if not text:
            try:
                text = response_obj.output_text or ""
            except Exception:
                try:
                    text = response_obj.get("output_text") or ""
                except Exception:
                    text = ""

        return (text or ""), (annotations or []), (sources or [])

    def _escape_link_text(self, s: str) -> str:
        s = s.replace("\\", "\\\\")
        s = s.replace("[", "\\[").replace("]", "\\]")
        s = s.replace("(", "\\(").replace(")", "\\)")
        return s

    def _apply_clickable_citations(self, text: str, annotations: List[Dict[str, Any]]) -> str:
        """
        Replaces cited spans with markdown links when url_citation annotations are present.
        Process in reverse index order to keep offsets stable.
        """
        if not text or not annotations:
            return text

        anns = []
        for a in annotations:
            at = getattr(a, "type", None) if not isinstance(a, dict) else a.get("type")
            if at != "url_citation":
                continue

            start = getattr(a, "start_index", None) if not isinstance(a, dict) else a.get("start_index")
            end = getattr(a, "end_index", None) if not isinstance(a, dict) else a.get("end_index")
            url = getattr(a, "url", None) if not isinstance(a, dict) else a.get("url")
            title = getattr(a, "title", None) if not isinstance(a, dict) else a.get("title")

            if start is None or end is None or not url:
                continue

            anns.append({
                "start": int(start),
                "end": int(end),
                "url": str(url),
                "title": str(title or ""),
            })

        # reverse order
        anns.sort(key=lambda x: x["start"], reverse=True)

        out = text
        for a in anns:
            s = a["start"]
            e = a["end"]
            if s < 0 or e <= s or e > len(out):
                continue

            span = out[s:e]
            link_text = self._escape_link_text(span.strip() or "source")
            out = out[:s] + f"[{link_text}]({a['url']})" + out[e:]
        return out

    def _format_web_sources_md(self, sources: List[Dict[str, Any]]) -> str:
        """
        Deterministic list of sources consulted (clickable markdown links).
        """
        if not sources:
            return ""

        lines = ["", "### WEB SOURCES"]
        idx = 1
        seen = set()

        for s in sources:
            url = ""
            title = ""
            try:
                url = (s.url or "").strip()
                title = (s.title or "").strip()
            except Exception:
                if isinstance(s, dict):
                    url = (s.get("url") or "").strip()
                    title = (s.get("title") or "").strip()

            if not url or url in seen:
                continue
            seen.add(url)

            if not title:
                title = url

            # escape brackets in title to keep markdown safe-ish
            safe_title = re.sub(r"[\[\]]", "", title).strip() or url
            lines.append(f"{idx}. [{safe_title}]({url})")
            idx += 1
            if idx > 30:
                break

        return "\n".join(lines).strip()
