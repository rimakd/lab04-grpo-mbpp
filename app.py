import os, re, sys, time, subprocess, tempfile, torch, streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = os.environ.get("MODEL_ID", "rimakd-ai/qwen2.5-1.5b-mbpp-grpo")
SYSTEM = "You are an expert Python programmer. Reply with only the Python code inside a ```python block."

EXAMPLES = {
    "Largest number": ("Write a function to find the largest number in a list.", "assert largest([3, 9, 2]) == 9"),
    "Prime check": ("Write a function to check if a number is prime.", "assert is_prime(7) == True"),
    "Reverse string": ("Write a function to reverse a string.", "assert reverse_string('abc') == 'cba'"),
    "Factorial": ("Write a function to compute the factorial of a number.", "assert factorial(5) == 120"),
}

st.set_page_config(page_title="PyGen | Python Code Generator", page_icon="🐍", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, .stApp, button, input, textarea { font-family: 'Inter', sans-serif !important; }
.stApp { background: linear-gradient(160deg, #0f172a 0%, #1e1b4b 55%, #312e81 100%); }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 800px; padding-top: 2rem; }
.hero { text-align: center; padding: 1.8rem 1rem; border-radius: 22px; margin-bottom: 1.4rem;
        background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.14); }
.hero h1 { color: #fff; font-weight: 800; font-size: 2.2rem; margin: 0 0 .4rem; }
.hero p  { color: #c7d2fe; margin: 0; font-size: 1rem; }
.pill { display: inline-block; margin-top: .9rem; padding: .25rem .9rem; border-radius: 999px;
        background: rgba(139,92,246,.25); border: 1px solid rgba(167,139,250,.5);
        color: #ddd6fe; font-size: .8rem; direction: ltr; }
[data-testid="stWidgetLabel"] p { color: #e0e7ff !important; font-weight: 600; text-align: left; }
.stTextArea textarea, .stTextInput input {
    background: rgba(255,255,255,.08) !important; color: #fff !important;
    border: 1px solid rgba(255,255,255,.22) !important; border-radius: 12px !important;
    direction: ltr; text-align: left; }
.stButton > button { width: 100%; border-radius: 12px; font-weight: 700; color: #fff;
    border: 1px solid rgba(255,255,255,.2); background: rgba(255,255,255,.08); }
.stButton > button:hover { border-color: #a78bfa; color: #fff; background: rgba(139,92,246,.25); }
.stButton > button[kind="primary"] { border: 0; padding: .7rem 1rem; font-size: 1.05rem;
    background: linear-gradient(90deg, #6366f1, #8b5cf6); }
.res { padding: .8rem 1rem; border-radius: 12px; margin-top: .6rem; font-weight: 600;  }
.ok  { background: rgba(34,197,94,.15); border: 1px solid rgba(34,197,94,.5); color: #bbf7d0; }
.bad { background: rgba(239,68,68,.15); border: 1px solid rgba(239,68,68,.5); color: #fecaca; }
.foot { text-align: center; color: #a5b4fc; font-size: .8rem; margin-top: 2rem; }
.stExpander, [data-testid="stCaptionContainer"] { color: #c7d2fe; }
.stMarkdown, .stMarkdown p, .stMarkdown strong { color: #e0e7ff !important; }
h1, h2, h3, h4, h5 { color: #ffffff !important; }
[data-baseweb="textarea"], [data-baseweb="base-input"], [data-baseweb="input"] {
    background: rgba(255,255,255,.08) !important; border-radius: 12px !important;
    border-color: rgba(255,255,255,.22) !important; }
[data-baseweb="textarea"] textarea, [data-baseweb="base-input"] input, [data-baseweb="input"] input {
    color: #ffffff !important; -webkit-text-fill-color: #ffffff !important; background: transparent !important; }
[data-testid="stExpander"] { background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.14); border-radius: 12px; }
[data-testid="stExpander"] summary p, [data-testid="stExpander"] label p, [data-testid="stTickBarMin"], [data-testid="stTickBarMax"] { color: #e0e7ff !important; }
[data-testid="stCaptionContainer"] p { color: #c7d2fe !important; }
</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="hero">
  <h1> 🧠 PyGen</h1>
  <p>Describe the function you need and let the model write the Python code</p>
  <span class="pill">Qwen2.5-1.5B · GRPO · {MODEL_ID}</span>
</div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the model (first time only)...")
def load():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev)
    return tok, model, dev


def run_test(code, test):
    src = code + "\n" + test + "\nprint('OK')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(src); path = f.name
    try:
        r = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=5)
        err = (r.stderr.strip().splitlines() or [""])[-1]
        return (r.returncode == 0 and "OK" in r.stdout), err
    except subprocess.TimeoutExpired:
        return False, "Timed out (5 seconds)"
    finally:
        os.unlink(path)


def set_example(task, test):
    st.session_state["task"] = task
    st.session_state["test"] = test


if "task" not in st.session_state:
    set_example(*EXAMPLES["Largest number"])

st.markdown("**Try a ready-made example:**")
cols = st.columns(len(EXAMPLES))
for col, (name, (t, ts)) in zip(cols, EXAMPLES.items()):
    col.button(name, on_click=set_example, args=(t, ts), key=f"ex_{name}")

task = st.text_area("Function description", key="task", height=110)
test = st.text_input("Example test (defines the function name)", key="test")
with st.expander("⚙️ Advanced settings"):
    max_new = st.slider("Max new tokens", 64, 512, 256, 32)

if st.button("✨ Generate code", type="primary"):
    if not task.strip():
        st.warning("Please enter a function description first.")
    else:
        tok, model, dev = load()
        user = task + (f"\nYour code should pass this test:\n{test}" if test.strip() else "")
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(dev)
        t0 = time.time()
        with st.spinner("The model is writing the code..."), torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
        text = tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
        m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
        code = (m[0] if m else text).strip()
        st.session_state["code"] = code
        st.session_state["secs"] = time.time() - t0

if "code" in st.session_state:
    st.markdown("#### 🧾 Generated code")
    st.code(st.session_state["code"], language="python")
    st.caption(f"⏱️ Generation time: {st.session_state['secs']:.1f} seconds")
    if test.strip():
        ok, err = run_test(st.session_state["code"], test)
        if ok:
            st.markdown('<div class="res ok">✅ The code passed the test</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="res bad">❌ The test failed<br><code>{err}</code></div>', unsafe_allow_html=True)

st.markdown('<div class="foot">Lab 04 · GenAI · Kasdi Merbah University, Ouargla</div>', unsafe_allow_html=True)
