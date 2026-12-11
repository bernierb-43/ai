import pathlib
# Builds site/index.html from src/. Run from anywhere: python3 weight-petrography/build.py
B = pathlib.Path(__file__).resolve().parent
js = "\n".join(pathlib.Path(f).read_text() for f in sorted(map(str, (B / "src/js").glob("*.js"))))
html = (B / "src/index.template.html").read_text().replace("/*__JS__*/", js.replace("</script", "<\\/script"))
(B / "site").mkdir(exist_ok=True); (B / "site/index.html").write_text(html); print("index.html", len(html), "bytes")
