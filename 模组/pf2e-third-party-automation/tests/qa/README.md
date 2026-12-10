# 全量测试

`run-suite.py` 跑模组下全部 `*.test.mjs`，把外部输入作为环境变量传进去，并核对：

- 每项外部输入的 SHA-256 与登记的一致；
- 没有测试文件被跳过、失败或少报用例；
- 运行期间模组文件没有变化；
- 与上一版的测试文件清单相比，没有测试文件消失（有意删掉的会列在 `retiredFiles`，此时 `status` 为 1）。

```bash
python -X utf8 -B tests/qa/run-suite.py --inputs <inputs.json> --label <名字> --jobs 3 [tests/某个.test.mjs ...]
```

`inputs.json` 放在模组目录外，结果也写在它所在的目录：

```json
{
  "source": "<模组目录的绝对路径>",
  "baseline": {"suite": {"path": "<上一版的全量结果 JSON>", "sha256": "<它的 SHA-256>"}},
  "fixtures": {"path": "<外部输入清单 fixtures.json>", "sha256": "<它的 SHA-256>"}
}
```

外部输入清单的格式是 `{"inputs": {"<环境变量名>": {"path": "...", "sha256": "..."}}}`，目录类输入的 `sha256` 留空。这些输入（PF2e 各版原版 bundle、Toolbelt、Patreon 等）有付费或第三方版权内容，不放进仓库。
