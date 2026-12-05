"""Plotly/matplotlib capture preamble and epilogue injected into sandbox scripts."""


def viz_preamble(sidecar_path: str) -> str:
    # fmt: off
    return f"""
import json as __json__
import base64 as __base64__
import io as __io__
import os as __os__

__captured_images__ = []
__captured_artifacts__ = []
__sidecar_path__ = r"{sidecar_path}"
__last_plotly_fig__ = [None]
__artifact_seq__ = [0]

def __register_artifact__(kind, mime, data_url, title=None, meta=None):
    __artifact_seq__[0] += 1
    idx = __artifact_seq__[0]
    rec = dict(
        id="artifact-" + str(idx),
        kind=kind,
        mime=mime,
        title=title or ("artifact_" + str(idx)),
        page_index=idx,
        bytes=len((data_url or "").encode("utf-8")),
        data_url=data_url,
        meta=meta or dict(),
    )
    __captured_artifacts__.append(rec)
    if isinstance(data_url, str) and data_url.startswith("data:"):
        __captured_images__.append(data_url)

def __plotly_dims__(fig):
    layout = getattr(fig, "layout", None)
    w, h = 800, 500
    if layout is not None:
        try:
            if getattr(layout, "width", None):
                w = int(layout.width)
        except (TypeError, ValueError):
            pass
        try:
            if getattr(layout, "height", None):
                h = int(layout.height)
        except (TypeError, ValueError):
            pass
    return max(400, min(w, 1200)), max(300, min(h, 900))

def __ensure_kaleido_browser__():
    try:
        import kaleido as __kaleido__
        if hasattr(__kaleido__, "get_chrome_sync"):
            __kaleido__.get_chrome_sync()
    except Exception as __ke:
        print(f"Kaleido browser setup: {{__ke}}")

def __plotly_html_fallback__(fig):
    import plotly.io as __pio__
    # Inline Plotly.js first — CDN scripts often fail inside blob: iframe previews.
    html_str = __pio__.to_html(fig, full_html=True, include_plotlyjs=True)
    if len(html_str.encode("utf-8")) > 2_000_000:
        html_str = __pio__.to_html(fig, full_html=True, include_plotlyjs="cdn")
    mode = "inline"
    if len(html_str.encode("utf-8")) > 2_000_000:
        mode = "cdn"
    data_url = "data:text/html;base64," + __base64__.b64encode(html_str.encode()).decode()
    __register_artifact__(
        "html",
        "text/html",
        data_url,
        title="plotly_html",
        meta=dict(renderer="plotly", html_mode=mode),
    )

def __capture_plotly_figure__(fig):
    import plotly.io as __pio__
    __last_plotly_fig__[0] = fig
    w, h = __plotly_dims__(fig)
    __ensure_kaleido_browser__()
    try:
        img_bytes = __pio__.to_image(
            fig, format="png", width=w, height=h, scale=1, engine="kaleido"
        )
        img_b64 = __base64__.b64encode(img_bytes).decode("utf-8")
        __register_artifact__(
            "image",
            "image/png",
            "data:image/png;base64," + img_b64,
            title="plotly_png",
            meta=dict(renderer="plotly"),
        )
    except Exception as e:
        print(f"Plotly capture failed: {{e}}")
        try:
            __plotly_html_fallback__(fig)
        except Exception as e2:
            print(f"Plotly HTML fallback failed: {{e2}}")

# --- Patch matplotlib ---
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def __patched_show__(*args, **kwargs):
        figs = [plt.figure(i) for i in plt.get_fignums()]
        for fig in figs:
            buf = __io__.BytesIO()
            fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white", edgecolor="none")
            buf.seek(0)
            img_b64 = __base64__.b64encode(buf.read()).decode("utf-8")
            __register_artifact__(
                "image",
                "image/png",
                "data:image/png;base64," + img_b64,
                title="matplotlib_png",
                meta=dict(renderer="matplotlib"),
            )
            buf.close()
        plt.close("all")

    plt.show = __patched_show__
except ImportError:
    pass

# --- Patch plotly ---
try:
    import plotly.graph_objects as __go__

    def __patched_fig_show__(self, *args, **kwargs):
        __capture_plotly_figure__(self)

    __go__.Figure.show = __patched_fig_show__

    try:
        import plotly.io as __pio__

        __orig_to_html__ = __pio__.to_html

        def __patched_to_html__(fig, *args, **kwargs):
            __last_plotly_fig__[0] = fig
            try:
                __plotly_html_fallback__(fig)
            except Exception:
                pass
            return __orig_to_html__(fig, *args, **kwargs)

        __pio__.to_html = __patched_to_html__
    except Exception:
        pass

    try:
        import plotly.subplots as __ps__

        __orig_make_subplots__ = __ps__.make_subplots

        def __patched_make_subplots__(*args, **kwargs):
            fig = __orig_make_subplots__(*args, **kwargs)
            __last_plotly_fig__[0] = fig
            return fig

        __ps__.make_subplots = __patched_make_subplots__
    except Exception:
        pass

    try:
        import plotly.express as __px__

        def __wrap_px_factory__(fn):
            def _wrapped(*args, **kwargs):
                fig = fn(*args, **kwargs)
                __last_plotly_fig__[0] = fig
                return fig

            return _wrapped

        for __px_name__ in ("bar", "box", "histogram", "scatter", "line", "violin", "strip"):
            __px_fn__ = getattr(__px__, __px_name__, None)
            if callable(__px_fn__):
                setattr(__px__, __px_name__, __wrap_px_factory__(__px_fn__))
    except Exception:
        pass
except ImportError:
    pass

# --- Patch PIL Image.show ---
try:
    from PIL import Image as __PILImage__

    def __patched_pil_show__(self, *args, **kwargs):
        buf = __io__.BytesIO()
        self.save(buf, format="PNG")
        buf.seek(0)
        img_b64 = __base64__.b64encode(buf.read()).decode("utf-8")
        __register_artifact__(
            "image",
            "image/png",
            "data:image/png;base64," + img_b64,
            title="pil_png",
            meta=dict(renderer="pil"),
        )
        buf.close()

    __PILImage__.Image.show = __patched_pil_show__
except ImportError:
    pass

"""
    # fmt: on


def viz_epilogue(sidecar_path: str) -> str:
    return f'''

# --- Flush unshown figures ---
try:
    import matplotlib.pyplot as plt
    if plt.get_fignums():
        plt.show()
except Exception:
    pass
try:
    if not __captured_images__ and __last_plotly_fig__[0] is not None:
        __capture_plotly_figure__(__last_plotly_fig__[0])
except Exception:
    pass

# --- Save captured images ---
try:
    with open(r"{sidecar_path}", "w") as __f__:
        __json__.dump(
            dict(
                artifacts=__captured_artifacts__,
                images=__captured_images__,
            ),
            __f__,
        )
except Exception:
    pass
'''
