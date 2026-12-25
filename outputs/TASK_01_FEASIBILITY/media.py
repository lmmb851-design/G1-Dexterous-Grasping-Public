"""Offline rendering of logged simulation states. Does not step or control dynamics."""

from execute import *
import imageio_ffmpeg, sys
from PIL import Image, ImageDraw, ImageFont

F = Path("FIGURES")
fontfile = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
ink = "#11273c"
accent = "#007e77"
red = "#b34824"
names = {
    "005": "汤罐",
    "013": "苹果",
    "009": "果冻粉盒",
    "017": "橙子",
    "006": "芥末瓶",
}


def text(img, p, l, size=23, col=ink):
    ImageDraw.Draw(img).text(p, l, font=font(size), fill=col)


@lru_cache(None)
def font(size):
    return ImageFont.truetype(fontfile, size, index=2)


def camera(center, dist, az, el):
    cam = mj.MjvCamera()
    cam.lookat[:] = center
    cam.distance = dist
    cam.azimuth = az
    cam.elevation = el
    return cam


def view(r, d, cam, groups=(0, 1, 2, 3)):
    opt = mj.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[list(groups)] = 1
    opt.sitegroup[:] = 0
    r.update_scene(d, camera=cam, scene_option=opt)
    return Image.fromarray(r.render())


def gallery():
    img = Image.new("RGB", (1660, 852), "#f3f7f8")
    text(img, (32, 16), "YCB  /  扫描外观与动力学碰撞体", 36)
    text(
        img,
        (34, 78),
        "同列使用相同视角与缩放。上排为扫描网格，下排为接触计算使用的轮廓。尺寸按局部 XYZ 全长标注，单位 mm。",
        22,
        accent,
    )
    for i, k in enumerate(meta):
        m = model(k)
        d = reset(m, settle(k, 0.001)[-1, 1:8])
        x = 32 + 320 * i
        for j in range(m.ngeom):
            if m.geom_bodyid[j] != m.body("target").id:
                m.geom_group[j] = 4
        with mj.Renderer(m, height=270, width=310) as r:
            cams = camera(d.qpos[18:21], max(meta[k]["dims"]) * 1.85, 240, -19)
            for j in range(2):
                pic = view(r, d, cams, ([2], [5])[j])
                img.paste(pic, (x, 190 + 284 * j))
            text(img, (x + 2, 135), k + "   " + names[k], 26)
            text(
                img,
                (x + 2, 756),
                " × ".join("%.1f" % (v * 1000) for v in meta[k]["dims"]),
                23,
            )
            text(
                img,
                (x + 2, 795),
                ["圆柱拟合", "扫描凸包", "有向包围盒", "扫描凸包", "三段凸包"][i],
                21,
                accent,
            )
    img.save(F / "models.png")


def inspect():
    m = model("005")
    d = mj.MjData(m)
    s = np.load("oracle/005_0_0_0.npz")
    d.qpos[:] = s["q"][3200]
    mj.mj_forward(m, d)
    img = Image.new("RGB", (1440, 810))
    with mj.Renderer(m, height=270, width=480) as r:
        for i in range(9):
            pic = view(r, d, camera([0.30, -0.27, 0.965], 0.45, 40 * i, -19))
            img.paste(pic, (480 * (i % 3), 270 * (i // 3)))
    img.save(F / "view.png")


if __name__ == "__main__" and sys.argv[1] == "gallery":
    gallery()


def movie(uid, title):
    k = uid[:3]
    m = model(k)
    d = mj.MjData(m)
    s = np.load("DATASET/traces/" + uid + ".npz")
    q = s["q"]
    f = s["forces"]
    gap = clearance(k, q[::16, 18:])
    scorecard = score(k, s)
    path = "VIDEOS/" + uid + ".mp4"
    frames = imageio_ffmpeg.write_frames(
        path,
        (960, 640),
        fps=25,
        codec="libx264",
        quality=8,
        output_params=["-threads", "2", "-movflags", "+faststart"],
    )
    frames.send(None)
    cam = camera([0.315, -0.218, 0.935], 0.515, 213, -26)
    stages = [
        (0, "初始位"),
        (0.1, "前往预抓取位"),
        (1.5, "接近"),
        (2.6, "闭合"),
        (5.8, "保持"),
        (6.3, "抬升"),
        (7.1, "空中保持"),
        (8.2, "水平搬运"),
        (9.3, "下降"),
        (10, "松手"),
        (11.25, "撤离"),
        (12, "静置检查"),
    ]
    with mj.Renderer(m, height=520, width=960) as r:
        for i in range(0, len(q), 16):
            t = i * dt
            d.qpos[:] = q[i]
            mj.mj_forward(m, d)
            canvas = Image.new("RGB", (960, 640), ink)
            canvas.paste(view(r, d, cam), (0, 56))
            text(
                canvas,
                (20, 8),
                "G1   /   Revo 2 Touch     •     " + names[k] + "    " + title,
                25,
                "white",
            )
            text(canvas, (720, 12), "MuJoCo   " + uid, 19, "#83e1d6")
            stage = [v for u, v in stages if t >= u][-1]
            text(canvas, (18, 589), f"{t:05.2f} s    {stage}", 23, "white")
            text(
                canvas,
                (275, 589),
                f"离桌 {gap[i // 16]:5.1f} mm       手部法向力和 {f[i, 1:7].sum():5.1f} N       着桌力 {f[i, 0]:5.1f} N",
                21,
                "#b1efe9",
            )
            ImageDraw.Draw(canvas).rectangle(
                (0, 576, int(t / 13 * 960), 580), fill="#52d9bf"
            )
            frames.send(np.asarray(canvas).tobytes())
            if i == 3200:
                canvas.save(F / (uid + ".png"))
    frames.close()
    print(uid, scorecard["failure_reason"], flush=True)


def candidates():
    k = "013"
    m = model(k)
    d = mj.MjData(m)
    img = Image.new("RGB", (1660, 810), "#f3f7f8")
    text(img, (30, 12), "同一苹果摆位的 10 个候选   /   接近结束时的实测姿态", 33)
    text(
        img,
        (32, 71),
        "YCB 013     ·     场景 0     ·     名义条件     ·     2.4 秒     ·     标注为水平角与原始末段判据结果",
        22,
        accent,
    )
    with mj.Renderer(m, height=240, width=310) as r:
        for i in range(10):
            file = Path(f"DATASET/traces/013_0_{i}_0.npz")
            x = 30 + (i % 5) * 320
            y = 130 + 330 * (i // 5)
            if not file.exists():
                text(img, (x, y + 85), f"C{i}  规划拒绝", 23, red)
                continue
            s = np.load(file)
            d.qpos[:] = s["q"][960]
            mj.mj_forward(m, d)
            pic = view(r, d, camera([0.30, -0.265, 0.913], 0.28, 192, -22))
            img.paste(pic, (x, y))
            result = score(k, s)["place_success"]
            a = 80 + offsets[i][0]
            text(
                img,
                (x + 5, y + 249),
                f"C{i}       {a}°       " + ("成功" if result else "失败"),
                23,
                accent if result else red,
            )
    img.save(F / "candidates.png")


if __name__ == "__main__" and sys.argv[1] == "movies":
    for uid, title in [
        ("005_0_0_0", "完整取放"),
        ("009_0_8_0", "意外碰撞"),
        ("013_0_0_0", "完整取放"),
        ("017_0_0_0", "提前松手"),
    ]:
        movie(uid, title)
if __name__ == "__main__" and sys.argv[1] == "candidates":
    from batch_day1 import offsets

    candidates()
