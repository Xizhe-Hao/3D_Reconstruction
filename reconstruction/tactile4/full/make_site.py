"""Adapt the v4 viewer template to Full 01. Do not edit the Pilot 04 deployment."""

import shutil
import sys
from pathlib import Path


def publish(root, base):
    source = Path(__file__).resolve().parent
    for name in ["index.html", "report.js", "report.css"]:
        shutil.copyfile(source / name, root / name)
    s = (base / "index.html").read_text()
    s = s.replace("PILOT 04", "FULL 01").replace(
        '<span class="chip">留出位置回放</span>',
        '<a href="../" style="color:#08776c">← 实验总览</a><select id="calib" aria-label="材料标定"><option value="full">全量材料</option><option value="prior">旧版材料</option></select>',
    )
    s = s.replace("贴片凹陷</th>", "反力 N</th>").replace(
        "单位 mm。5 组 A1 留出记录等权，使用相同加载帧。贴片凹陷列评估进入求解器之前的触觉预测。最后一行额外输入实测力。",
        "固定对照表。9 组留出记录等权，外围和轮廓单位 mm。最后一行输入了实测力。上方切换材料只改变回放与反力曲线。",
    )
    s = s.replace("整块海绵 · 留出位置误差", "全量标定 · 留出位置误差").replace(
        "旧版、新材料参数", "原标定、新材料参数"
    )
    s = s.replace("当前记录的加载抽帧均值", "固定对照，当前记录的加载抽帧均值")
    s = s.replace("有效横向系数落在搜索下界", "当前使用等效横向参数")
    (root / "replay/index.html").write_text(s)
    s = (base / "demo.js").read_text()
    a = s.index(" const [{clips,metrics,comparison}")
    b = s.index(" $('adc').innerHTML", a)
    s = (
        s[:a]
        + """ const query=new URLSearchParams(location.search)
 const prior=query.get('fit')==='prior'
 $('calib').value=prior?'prior':'full'
 $('calib').onchange=()=>{query.set('fit',$('calib').value);query.set('clip',$('sample').value);query.set('at',n);location.search=query.toString()}
 const [{clips,metrics,comparison},volumes,scans]=await Promise.all([get(prior?'prior-data.json':'data.json'),get(prior?'prior-volume.json':'volume.json'),get('scans.json')])
 if(['0','1','2'].includes(query.get('clip')))$('sample').value=query.get('clip')
 let resume=query.get('at')
"""
        + s[b:]
    )
    s = s.replace(
        "n=row.force.indexOf(Math.max(...row.force));slider.max=",
        "n=resume!==null&&Number.isInteger(+resume)&&+resume>=0&&+resume<row.ids.length?+resume:row.force.indexOf(Math.max(...row.force));resume=null;slider.max=",
    )
    s = (
        s.replace("联合训练", "入选网络")
        .replace("只改物理", "只换材料")
        .replace("触觉重建", "共享核重建")
    )
    s = s.replace(
        "+'　|　入选网络 '+signed(summary.metrics.net.inward)",
        "+'　|　入选网络 + 全量材料 '+signed(summary.metrics.net.inward)+(prior?'　|　入选网络 + 旧材料 '+signed(summary.metrics.prior.inward):'')",
    )
    s = s.replace("metrics.test.mae", "metrics.test.visible")
    (root / "replay/demo.js").write_text(s)
    s = (
        (base / "play/index.html")
        .read_text()
        .replace("实测回放", "三维回放")
        .replace("法向载荷等于", "法向载荷等于")
    )
    s = s.replace(
        '<p id="validation">',
        '<p>本页使用全量拟合的材料参数。16 路虚拟传感器沿用已训练的法向压入模型，独立于表面预测网络。</p><p id="validation">',
    )
    (root / "replay/play/index.html").write_text(s)


if __name__ == "__main__":
    publish(Path(sys.argv[1]), Path(sys.argv[2]))
