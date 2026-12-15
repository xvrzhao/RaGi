# RAG 分块预览（人工核对用）

- 源文件：`SSL 2 声卡用户指南.pdf`
- doc_id：`0742d2952dd0474f0bd8d913674f5b9aa991abaf71bcf84cb8851236de2ec2ed`
- 解析器版本：`1.0.0`
- 分块数量：text 15 / table 12 / image 27，共 54
- Tokenizer：`BAAI/bge-m3`（token 数按 embedding_text = 标题路径 + 内容 计算）
- 分块参数：目标 500–800 tokens，硬上限 8192，过小阈值 100，重叠 10%
- 说明：正文大部分页面为矢量轮廓，经 macOS Vision OCR 提取；`[表: ...]` / `[图: ...]` 是原位占位符，对应独立 chunk。
- 校验结果：通过

---

## #000 · text · PDF p.2 / 书页 1 · 748 tokens

- chunk_id: `text-0742d295-0000`
- 标题路径: `SSL 2 入门简介`
- 识别信息: extraction=ocr_vector_outline，is_ocr=true，ocr_conf=0.684
- bbox: p2:[636.8, 66.0, 808.0, 90.5]; p2:[636.8, 97.9, 1155.1, 138.3]; p2:[636.8, 154.2, 743.2, 165.2]; p2:[635.6, 167.6, 1155.1, 221.5]; ... 共 12 处
- 字段: contains_code=false，code_languages=[]，heading_paths=5 个章节路径

**content**（748 tokens）：

```text
SSL 2 入门简介

恭喜你入手了SSL 2 USB音频设备。现在，不论你是想录制还是创作，一切都将变得唾手可得。是不是已经跃跃欲试？那么这本《用户指南》就是你尽快上手的秘籍宝典——我们希望提供尽可能多的实用信息和价值参考，让你的SSL 2物尽其用。如果过程中遇到困难，没关系，我们的网站同样提供了很多有用的资源，帮你解围。

从Abbey Road到你的桌面

要说过去四十年，唱片制作业内最璀璨的核心，当属SSL。如果你曾经涉足专业录音室，或看过一些关于经典专辑幕后制作的纪录片，那么你很有可能已经和SSL有过一面之缘。我们现在说的是像Abbey Road或Larrabee这样的工作室；The Beatles的音乐摇篮；Michael Jackson的传奇专辑《Dangerous》诞生地或Conway Recording Studios这样，定期接待Taylor Swift，Pharrell Williams和Daft Punk等著名音乐人的地方。要知道全球配备SSL的工作室不计其数，所以这份清单还远不止这些。

当然如今，你不需要再去大型商业工作室录制音乐了——你只需要一台笔记本，一个麦克风和音频设备⋯⋯终于到了SSL 2登场的时候了。四十多年来，我们以前无古人后无来者的标准，致力于打造最好的音控台，这些积累将我们带到了一个崭新的转折点。有了SSL 2，你可以在自己的电脑上随心所欲地开展音乐之旅⋯⋯无论身在何处！

技术卓越成就尽兴创作

没有人比我们更了解录音流程。SSL音控台（例如4000E /G，XL 9000J/ K，以及最近的AWS和Duality）之所以获得广泛成功，是建立在“如何让全球音乐人发挥创造性“的全面和详细了解之上。简单来说，录音设备在整个音乐制作过程中要尽可能地“无形”。当创意开始灵光乍现，技术则必须毫不费力地捕捉这些转瞬即逝的瞬间。所以有效的工作流程至关重要，而出色的声音则必不可少。

SSL音控台的设计以工作流程为核心，确保当灵感来袭时能即时捕捉艺术家的愿景。SSL音频电路按照最高标准进行工程设计，提供无可挑剔的声音质量。即便是最后一个音符，动态的变化波动和再细微的音乐差别，都能一一捕捉。

站在巨人的肩膀上

为了满足全球顶尖制作人的严格需求，SSL从未停止成长的脚步。作为企业，我们不断创新研发，确保持续达标乃至突破。我们认真聆听，用实力营造口碑。让技术为创作者提供平台，帮助而非阻碍音乐的表现，因为归根结底，没有了出色的呈现，一首歌再好也只是纸上谈兵。

开始你的SSL旅程

SSL 2和SSL 2+对我们来说是全新的一页，我们将多年经验倾注其中，这样一来你就能专心于创作，而让我们处理声音。你会跟随许多艺术家的脚步，他们创作出了数以千计的大热唱片。这些艺术家们还在继续使用着SSL控制台创作着；从Dr.Dre到Madonna,Timbaland到Green Day，从Ed Sheeran到The Killers，无论你受到谁的影响...你都可以放心使用。
```

---

## #001 · text · PDF p.3 / 书页 3 · 559 tokens

- chunk_id: `text-0742d295-0001`
- 标题路径: `总览`
- 识别信息: extraction=live_text，is_ocr=false
- 关联 chunk: `table-0742d295-0002`
- bbox: p3:[637.8, 63.5, 685.8, 91.4]; p3:[638.1, 101.2, 724.0, 117.5]; p3:[637.8, 126.4, 1159.0, 163.4]; p3:[637.8, 182.4, 1154.7, 219.4]; ... 共 17 处
- 字段: contains_code=false，code_languages=[]，heading_paths=4 个章节路径

**content**（559 tokens）：

```text
总览

什么是SSL 2？

SSL 2是一个USB驱动的音频界面，它能让你在电脑上获得录音室级别的声音质量的输入和输出，伴随着尽可能少的杂质，你将获得满分的创造力。在Mac平台上，它符合通用标准，这意味着你不需要安装任何音频驱动软件。在PC上，你会需要安装我们的SSL USB音频ASIO/WDM驱动，你可以在我们的网站上找到它，查看「快速开始」章节的内容以取得更多资讯。

一旦你做好了这件事，你就可以准备开始连接你的话筒或是乐器到我们后面板的Combo XLR接口中去了。从这些接口接受来的信号将会被送到你最喜欢的音乐创意软件或DAW中。而你DAW中的输出音频信号（或者是你最喜欢的媒体播放器）可以被输出到扬声器或是你的耳机中去，这样你来，你就可以以一个很高的清晰度听到你的创意作品了。

功能
• 两个SSL设计的话放，带有无与伦比的EIN性能和很大的增益范围。
• 每个通道带有传奇的4K按钮 - 它能为输入内容带来模拟染色增强，这受到了我们的4000系列产品的启发。
• 一个专业级耳机输出，带有强劲动力。
• 24-bit / 192 kHz AD/DA转换 - 可以捕捉并听见你所有的创意。
• 易用的监听音量控制，为严肃的低延迟监听功能设计。
• 2个平衡输出，拥有巨大的动态范围。
• SSL生产套装套装：包括有SSL Native Vocalstrip 2和Drumstrip DAW 插件，以及更多！
• USB 2.0驱动，不需要额外的电源。
• K-Lock接口，保护你的SSL 2。

SSL 2 对比 SSL 2+

哪一个才最适合你，SSL 2还是SSL 2+？以下这个表格可以帮助你比较并分析两者之间的区别。两者都有两个输入接口和平衡输出接口可以连接你的扬声器。SSL 2+给你更多一点东西，它拥有额外一个专业的高推力耳机接口，并带有独立的音量控制，这样如果你需要和别人一起录音的话就会非常好用。另外，这一额外的耳机输出可以单独控制音量。SSL 2+还提供了额外的输出选项以方便DJ使用。最后，传统的MIDI输入和输出可以让你连接鼓组或者是键盘。
[表: table_p03_01]
```

---

## #002 · table · PDF p.3 / 书页 3 · 367 tokens

- chunk_id: `table-0742d295-0002`
- 标题路径: `总览 > SSL 2 对比 SSL 2+`
- 识别信息: extraction=live_text_table，is_ocr=false
- 关联 chunk: `text-0742d295-0001`
- bbox: p3:[637.8, 488.6, 1155.1, 634.1]
- 表格: table_id=`table_p03_01`，表题=`SSL 2与SSL 2+简单比一比`，行数=9，part 1/1
- 原表 HTML 已存于 JSON；截图: `assets/tables/table_p03_01.png`

![table_p03_01](assets/tables/table_p03_01.png)

**content**（367 tokens）：

```text
[表: table_p03_01]
表题：SSL 2与SSL 2+简单比一比
说明：哪一个才最适合你，SSL 2还是SSL 2+？以下这个表格可以帮助你比较并分析两者之间的区别。两者都有两个输入接口和平衡输出接口可以连接你的扬声器。SSL 2+给你更多一点东西，它拥有额外一个专业的高推力耳机接口，并带有独立的音量控制，这样如果你需要和别人一起录音的话就会非常好用。另外，这一额外的耳机输出可以单独控制音量。SSL 2+还提供了额外的输出选项以方便DJ使用。最后，传统的MIDI输入和输出可以让你连接鼓组或者是键盘。
行数据：
- 功能：最适合 | SSL 2：个人用户 | SSL 2+：与他人合作
- 功能：话筒、线路、乐器输入 | SSL 2：2 | SSL 2+：2
- 功能：传奇的4K按钮 | SSL 2：Yes | SSL 2+：Yes
- 功能：平衡立体声输出 | SSL 2：Yes | SSL 2+：Yes
- 功能：非平衡输出 | SSL 2：- | SSL 2+：Yes
- 功能：耳机输出 | SSL 2：1 | SSL 2+：2
- 功能：低延迟监听控制 | SSL 2：Yes | SSL 2+：Yes
- 功能：MIDI I/O | SSL 2：- | SSL 2+：Yes
- 功能：USB 驱动 | SSL 2：Yes | SSL 2+：Yes
```

---

## #003 · text · PDF p.4 / 书页 4–5 · 795 tokens

- chunk_id: `text-0742d295-0003`
- 标题路径: `开始使用`
- 识别信息: extraction=mixed，is_ocr=true，ocr_conf=0.6641
- 关联 chunk: `image-0742d295-0004`, `image-0742d295-0005`, `image-0742d295-0006`
- bbox: p4:[36.6, 66.9, 130.9, 90.9]; p4:[35.5, 101.5, 62.3, 117.5]; p4:[35.5, 126.0, 294.6, 138.3]; p4:[52.6, 154.2, 78.2, 165.2]; ... 共 35 处
- 字段: contains_code=false，code_languages=[]，heading_paths=12 个章节路径

**content**（795 tokens）：

```text
开始使用

开箱

我们很用心地包装了这个产品，在盒子当中，你会发现以下部件：

SSL 2

快速启动/安全指南

1m长C to C USB线缆

1m长A to C USB线缆

USB线缆和电源
[图: image_p04_01]

请使用我们提供的USB线缆（C to C或者是C to A）来连接SSL 2到你的电脑。SSL 2背后的数据接口是一个C型的USB口。你电脑上USB数据口的类型决定了你将会使用包装中的哪一条USB线缆来使用。新式的电脑可能会有「C」口，而更旧些的电脑可能有「A」口，由于这是一台USB 2.0设备，所以无论你用什么线缆都不会影响实际的表现。

SSL 2完全由电脑的USB供电，所以不要求由额外的电源供电设备。当这个设备接收到正确的电源时，绿色的USB LED灯会闪烁一个稳定的绿色灯光。为了获得最佳的可靠性和性能，我们建议你使用我们提供的USB线缆。长的USB线材，比如大于3M的线缆，我们不推荐你使用那些，因为它们有可能在使用过程中无法保持稳定的性能。

USB 拓展器

只要条件允许，就尽量把你的SSL 2连接到你电脑上单独的USB插口。这可以给你提供一个尽可能稳定、干净的USB电源。不过，如果你确实需要连接到一个USB 2.0拓展器上的话，我们也建议你选择尽可能高质量的设备来获得最佳的性能 - 并不是所有USB拓展器都是质量一样的。在SSL 2，我们将USB电路所能带来的动力利用到了极限，所以，一些质量较低的USB拓展器可能不能提供足够质量的电源。你可以查看我们的FAQ（solidstatelogic.com/support）来看看我们推荐的USB拓展器。

安全须知

请在使用之前阅读我们的重要安全提示。

系统要求

Mac和Windows操作系统和硬件都会持续不断地发生迭代。请搜索SSL 2 Compatibility来查看你的系统是否是兼容的。

注册你的SSL 2

注册你的SSL USB音频接口可以让你访问我们的很多专属软件和其他行业领军的软件- 我们将这个无与伦比的插件称为「SSL Production Pack」。
[图: image_p04_02]

想要注册你的产品，去往 www.solidstatelogic.com/get-started 并跟随屏幕上的提示操作就好。在这个注册的过程中，你会需要输入产品的序列号。你可以在产品的底座上发现它们。
[图: image_p04_03]

一旦你完成了注册，所有你能够使用的软件都会展示在你的登陆界面页面中。你可以随时回到这个页面，只要在www.solidstatelogic.com/login 登陆就可以。

SSL Production Pack 是什么？

SSL Production Pack是一个来自SSL和其他第三方公司的独立软件包。想要了解更多，请访问SSL 2产品页面。

内含什么？

DAW
- Avid Pro Tools® | First 和一个独占的SSL套件AAX插件
- Ableton® Live Lite™

虚拟软件、采样和采样播放器
- Native Instruments® Hybrid Keys™ & Komplete Start™
- 1.5GB complimentary samples from Loopcloud™， 专门为SSL打造

SSL 原生插件
- SSL Native Vocalstrip 2 和 Drumstrip DAW 插件完整授权
- 6个月延长试用：所有其他SSL Native Plug-ins in the range（包括 Channel Strip, Bus Compressor，X-Saturator 和更多）
```

---

## #004 · image · PDF p.4 / 书页 4 · 159 tokens

- chunk_id: `image-0742d295-0004`
- 标题路径: `开始使用 > USB线缆和电源`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.6667
- 关联 chunk: `text-0742d295-0003`
- bbox: p4:[463.0, 230.0, 574.4, 564.4]
- 图片: image_id=`image_p04_01`，uri=`assets/images/image_p04_01.png`，图题=``
- 前文: USB线缆和电源
- 后文: 请使用我们提供的USB线缆（C to C或者是C to A）来连接SSL 2到你的电脑。SSL 2背后的数据接口是一个C型的USB口。你电脑上USB数据口的类型决定了你将会使用包装中的哪一条USB线缆来使用。新式的电脑可能会有「C」口，而更旧些的电脑可能有「A」口，由于这是一台USB 2.0设备，所以无论你用什么线缆都

![image_p04_01](assets/images/image_p04_01.png)

**content**（159 tokens）：

```text
[图: image_p04_01]
图内文字：USB Power LED
MONITOR MIX
STERE（）
INPUT
PHONES
10
前文：USB线缆和电源
后文：请使用我们提供的USB线缆（C to C或者是C to A）来连接SSL 2到你的电脑。SSL 2背后的数据接口是一个C型的USB口。你电脑上USB数据口的类型决定了你将会使用包装中的哪一条USB线缆来使用。新式的电脑可能会有「C」口，而更旧些的电脑可能有「A」口，由于这是一台USB 2.0设备，所以无论你用什么线缆都不会影响实际的表现。
```

---

## #005 · image · PDF p.4 / 书页 5 · 138 tokens

- chunk_id: `image-0742d295-0005`
- 标题路径: `开始使用 > 注册你的SSL 2`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.5
- 关联 chunk: `text-0742d295-0003`
- bbox: p4:[682.6, 125.6, 1096.4, 326.6]
- 图片: image_id=`image_p04_02`，uri=`assets/images/image_p04_02.png`，图题=``
- 前文: 注册你的SSL USB音频接口可以让你访问我们的很多专属软件和其他行业领军的软件- 我们将这个无与伦比的插件称为「SSL Production Pack」。
- 后文: 想要注册你的产品，去往 www.solidstatelogic.com/get-started 并跟随屏幕上的提示操作就好。在这个注册的过程中，你会需要输入产品的序列号。你可以在产品的底座上发现它们。

![image_p04_02](assets/images/image_p04_02.png)

**content**（138 tokens）：

```text
[图: image_p04_02]
图内文字：http://www.solidstatelogic.com/get-started
www
前文：注册你的SSL USB音频接口可以让你访问我们的很多专属软件和其他行业领军的软件- 我们将这个无与伦比的插件称为「SSL Production Pack」。
后文：想要注册你的产品，去往 www.solidstatelogic.com/get-started 并跟随屏幕上的提示操作就好。在这个注册的过程中，你会需要输入产品的序列号。你可以在产品的底座上发现它们。
```

---

## #006 · image · PDF p.4 / 书页 5 · 153 tokens

- chunk_id: `image-0742d295-0006`
- 标题路径: `开始使用 > 注册你的SSL 2`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.75
- 关联 chunk: `text-0742d295-0003`
- bbox: p4:[778.6, 386.3, 1013.8, 434.3]
- 图片: image_id=`image_p04_03`，uri=`assets/images/image_p04_03.png`，图题=`请注意：序列号以 S2 起头`
- 前文: 想要注册你的产品，去往 www.solidstatelogic.com/get-started 并跟随屏幕上的提示操作就好。在这个注册的过程中，你会需要输入产品的序列号。你可以在产品的底座上发现它们。
- 后文: 一旦你完成了注册，所有你能够使用的软件都会展示在你的登陆界面页面中。你可以随时回到这个页面，只要在www.solidstatelogic.com/login 登陆就可以。

![image_p04_03](assets/images/image_p04_03.png)

**content**（153 tokens）：

```text
[图: image_p04_03]
图题：请注意：序列号以 S2 起头
图内文字：XX-XXXXXX-XXXXXXXXXXXX
SERIAL NUMBER
前文：想要注册你的产品，去往 www.solidstatelogic.com/get-started 并跟随屏幕上的提示操作就好。在这个注册的过程中，你会需要输入产品的序列号。你可以在产品的底座上发现它们。
后文：一旦你完成了注册，所有你能够使用的软件都会展示在你的登陆界面页面中。你可以随时回到这个页面，只要在www.solidstatelogic.com/login 登陆就可以。
```

---

## #007 · text · PDF p.5–6 / 书页 6–8 · 578 tokens

- chunk_id: `text-0742d295-0007`
- 标题路径: `开始使用`
- 识别信息: extraction=mixed，is_ocr=true，ocr_conf=0.5839
- 关联 chunk: `image-0742d295-0008`, `image-0742d295-0009`, `image-0742d295-0010`, `image-0742d295-0011`, `image-0742d295-0012`, `image-0742d295-0013`, `image-0742d295-0014`
- bbox: p5:[35.5, 66.0, 118.6, 82.0]; p5:[182.1, 90.5, 399.7, 101.6]; p5:[136.3, 113.7, 444.0, 218.3]; p5:[55.0, 316.9, 273.8, 341.5]; ... 共 25 处
- 字段: contains_code=false，code_languages=[]，heading_paths=5 个章节路径

**content**（578 tokens）：

```text
快速开始/安装
1. 使用附赠的USB线缆连接你的电脑和SSL USB音频接口
[图: image_p05_01]
2. 去到「系统设置」-「声音」中选择SSL 2作为输入和输出设备（Mac电脑不需要安装音频驱动）
[图: image_p05_02]
3. 打开你最喜欢的音频播放器或者是DAW开动起来吧
2. 去到 www.solidstatelogic.com/support/downloads 下载并安装SSL USB ASIO/WDM音频驱动
[图: image_p05_03]
3. 去到「控制面板」-「声音」中选择SSL 2 USB作为默认的播放和录音设备。
[图: image_p05_04]

什么都听不到？

如果你遵循快速开始指南的步骤后，依然没有能够听到声音出来，就请检查你的监听音量按钮的位置。当旋钮在最左侧时，你只能听到输入设备的声音，当旋钮在最右侧时，你可以听到你的播放软件和DAW的声音。
[图: image_p05_05]

在你的DAW中，请确保你在音频设置中已经选择了SSL 2作为播放设备

选择SSL 2作为你的DAW音频设备

如果你遵循了快速开始/安装指南部分的说明的话，那现在就可以开始打开你的DAW并创作音乐了。在SSL Production Pack中我们为你准备了Pro Tools | First和Ableton Live Lite的软件，不过你也可以使用任何一个支持Core Audio或是ASIO/WDM的软件。

无论你使用的是哪一个DAW，你需要确保你已经将SSL 2选择为了你的音频设备。下面我们展示了如何在Pro Tools | First和Ableton Live Lite中做到这点。如果你还不是很确定，请参考你的DAW使用手册来确保设置成功。

Pro Tools | First 设置

打开 Pro Tools | First 并且去往设置菜单当中，选择播放引擎，确保SSL 2已经被选择上了，并且输出接口选择的是Output 1-2，因为这些输出会被连接到你的扬声器上。

注意：在Windows上，确保播放引擎选择了SSL 2 ASIO，以获得最佳的性能。
[图: image_p06_01]

Ableton Live Lite 设置

打开Live Lite并且定位到设置面板中。确保SSL 2已经选择为Audio input Device和Audio Output Device

注意：在Windows中，确保Driver Type设置为了ASIO以获得最佳的性能。
[图: image_p06_02]
```

---

## #008 · image · PDF p.5 / 书页 6 · 83 tokens

- chunk_id: `image-0742d295-0008`
- 标题路径: `开始使用 > 快速开始/安装`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=1.0
- 关联 chunk: `text-0742d295-0007`
- bbox: p5:[136.3, 113.7, 444.0, 218.3]
- 图片: image_id=`image_p05_01`，uri=`assets/images/image_p05_01.png`，图题=``
- 前文: 1. 使用附赠的USB线缆连接你的电脑和SSL USB音频接口
- 后文: 2. 去到「系统设置」-「声音」中选择SSL 2作为输入和输出设备（Mac电脑不需要安装音频驱动）

![image_p05_01](assets/images/image_p05_01.png)

**content**（83 tokens）：

```text
[图: image_p05_01]
图内文字：or
前文：1. 使用附赠的USB线缆连接你的电脑和SSL USB音频接口
后文：2. 去到「系统设置」-「声音」中选择SSL 2作为输入和输出设备（Mac电脑不需要安装音频驱动）
```

---

## #009 · image · PDF p.5 / 书页 6 · 107 tokens

- chunk_id: `image-0742d295-0009`
- 标题路径: `开始使用 > 快速开始/安装`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.5
- 关联 chunk: `text-0742d295-0007`
- bbox: p5:[36.4, 365.7, 285.6, 565.1]
- 图片: image_id=`image_p05_02`，uri=`assets/images/image_p05_02.png`，图题=``
- 前文: 2. 去到「系统设置」-「声音」中选择SSL 2作为输入和输出设备（Mac电脑不需要安装音频驱动）
- 后文: 3. 打开你最喜欢的音频播放器或者是DAW开动起来吧

![image_p05_02](assets/images/image_p05_02.png)

**content**（107 tokens）：

```text
[图: image_p05_02]
图内文字：Sound Effects
Aggregane Device
Aggregate davice
LogMeln Femote Sound
Settings for the selected device：
前文：2. 去到「系统设置」-「声音」中选择SSL 2作为输入和输出设备（Mac电脑不需要安装音频驱动）
后文：3. 打开你最喜欢的音频播放器或者是DAW开动起来吧
```

---

## #010 · image · PDF p.5 / 书页 6 · 157 tokens

- chunk_id: `image-0742d295-0010`
- 标题路径: `开始使用 > 快速开始/安装`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.5
- 关联 chunk: `text-0742d295-0007`
- bbox: p5:[310.5, 372.0, 521.1, 536.3]
- 图片: image_id=`image_p05_03`，uri=`assets/images/image_p05_03.png`，图题=``
- 前文: 2. 去到 www.solidstatelogic.com/support/downloads 下载并安装SSL USB ASIO/WDM音频驱动
- 后文: 3. 去到「控制面板」-「声音」中选择SSL 2 USB作为默认的播放和录音设备。

![image_p05_03](assets/images/image_p05_03.png)

**content**（157 tokens）：

```text
[图: image_p05_03]
图内文字：Welcome to the SSl USB Audio
Driver v4.67.0 Selup Wizard
This wizard wil guide you through the instalation of SSL usB
Audio Drivcr v4.67.0.
Itis recommended that you dose aill other applications
computer.
Cid Ncxt to continuc.
Solid State Logic
Cance
前文：2. 去到 www.solidstatelogic.com/support/downloads 下载并安装SSL USB ASIO/WDM音频驱动
后文：3. 去到「控制面板」-「声音」中选择SSL 2 USB作为默认的播放和录音设备。
```

---

## #011 · image · PDF p.5 / 书页 6 · 59 tokens

- chunk_id: `image-0742d295-0011`
- 标题路径: `开始使用 > 快速开始/安装`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.5
- 关联 chunk: `text-0742d295-0007`
- bbox: p5:[345.9, 602.6, 483.8, 758.6]
- 图片: image_id=`image_p05_04`，uri=`assets/images/image_p05_04.png`，图题=``
- 前文: 3. 去到「控制面板」-「声音」中选择SSL 2 USB作为默认的播放和录音设备。
- 后文: 

![image_p05_04](assets/images/image_p05_04.png)

**content**（59 tokens）：

```text
[图: image_p05_04]
图内文字：Condigure
前文：3. 去到「控制面板」-「声音」中选择SSL 2 USB作为默认的播放和录音设备。
```

---

## #012 · image · PDF p.5 / 书页 7 · 142 tokens

- chunk_id: `image-0742d295-0012`
- 标题路径: `开始使用 > 什么都听不到？`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.8333
- 关联 chunk: `text-0742d295-0007`
- bbox: p5:[641.1, 173.5, 1155.6, 474.3]
- 图片: image_id=`image_p05_05`，uri=`assets/images/image_p05_05.png`，图题=``
- 前文: 如果你遵循快速开始指南的步骤后，依然没有能够听到声音出来，就请检查你的监听音量按钮的位置。当旋钮在最左侧时，你只能听到输入设备的声音，当旋钮在最右侧时，你可以听到你的播放软件和DAW的声音。
- 后文: 在你的DAW中，请确保你在音频设置中已经选择了SSL 2作为播放设备

![image_p05_05](assets/images/image_p05_05.png)

**content**（142 tokens）：

```text
[图: image_p05_05]
图内文字：监听控制
输入
INPUT
USB
音箱及耳机
监听控制
播放器和DAW
INPUT
USB
前文：如果你遵循快速开始指南的步骤后，依然没有能够听到声音出来，就请检查你的监听音量按钮的位置。当旋钮在最左侧时，你只能听到输入设备的声音，当旋钮在最右侧时，你可以听到你的播放软件和DAW的声音。
后文：在你的DAW中，请确保你在音频设置中已经选择了SSL 2作为播放设备
```

---

## #013 · image · PDF p.6 / 书页 8 · 101 tokens

- chunk_id: `image-0742d295-0013`
- 标题路径: `开始使用 > 选择SSL 2作为你的DAW音频设备 > Pro Tools | First 设置`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.5
- 关联 chunk: `text-0742d295-0007`
- bbox: p6:[36.0, 381.3, 262.8, 538.4]
- 图片: image_id=`image_p06_01`，uri=`assets/images/image_p06_01.png`，图题=``
- 前文: 注意：在Windows上，确保播放引擎选择了SSL 2 ASIO，以获得最佳的性能。
- 后文: 

![image_p06_01](assets/images/image_p06_01.png)

**content**（101 tokens）：

```text
[图: image_p06_01]
图内文字：Playback Engine
Playback Engine: ssL 2
Outout 1-2
Default Output：
Sample Rate: 44.1 kHz
Optimize Engine for：
Record
Playback
OK
前文：注意：在Windows上，确保播放引擎选择了SSL 2 ASIO，以获得最佳的性能。
```

---

## #014 · image · PDF p.6 / 书页 8 · 81 tokens

- chunk_id: `image-0742d295-0014`
- 标题路径: `开始使用 > 选择SSL 2作为你的DAW音频设备 > Ableton Live Lite 设置`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.5
- 关联 chunk: `text-0742d295-0007`
- bbox: p6:[320.8, 327.5, 552.8, 612.3]
- 图片: image_id=`image_p06_02`，uri=`assets/images/image_p06_02.png`，图题=``
- 前文: 注意：在Windows中，确保Driver Type设置为了ASIO以获得最佳的性能。
- 后文: 

![image_p06_02](assets/images/image_p06_02.png)

**content**（81 tokens）：

```text
[图: image_p06_02]
图内文字：Prcfcrcnccs
Library
Record
Warp
9.12 mms
Overall Lalency
前文：注意：在Windows中，确保Driver Type设置为了ASIO以获得最佳的性能。
```

---

## #015 · text · PDF p.6–7 / 书页 9–10 · 637 tokens

- chunk_id: `text-0742d295-0015`
- 标题路径: `前控制面板`
- 识别信息: extraction=mixed，is_ocr=true，ocr_conf=0.7265
- 关联 chunk: `image-0742d295-0016`
- bbox: p6:[638.1, 64.7, 759.1, 90.5]; p6:[635.6, 102.7, 777.4, 118.7]; p6:[965.4, 67.9, 1154.6, 562.7]; p6:[636.8, 126.0, 940.0, 138.3]; ... 共 19 处
- 字段: contains_code=false，code_languages=[]，heading_paths=9 个章节路径

**content**（637 tokens）：

```text
前控制面板

Input Channels 输入通道
[图: image_p06_03]

这个章节我们讨论了通道1上的控制选项。而通道2的控制选项是完全一样的。

+48V

这个开关可以打开Combo XLR接口上的幻象电源功能，它可以通过线缆传输给话筒。幻象电源在使用电容话筒时是必要的。动圈话筒不需要幻象电源。

LINE

这个开关可以改变输入信号源。连接线路级别信号的音源（比如键盘、合成器），可以使用Jack线缆插入到背后的Combo XLR-Jack输入接口中。

HI-Z

这个开关可以改变线路输入的阻抗，以使其更能够适应吉他或是贝斯。这个功能只在LINE开关启动时有效。按下HI-Z而不开启LINE是没有用的。

LED METERING

5个LED灯显示了你现在录制的音量。能够时常保持在「-20」的位置上是一个不错的情况。通常来说，声音到「-10」也是ok的。如果你的信号打到了0点，那就会发生削波，而你需要降低增益量。这里的单位是dBFS。

GAIN

这个控制器可以来调整话放的增益量。校准这个按钮来让你在录音的大多数时候LED灯都能保持在三个全绿的状态。这代表着你有一个健康的录制环境。

LEGACY 4K - 模拟增强效果

启动这个按钮可以让你的声音增添一些模拟信号的魔力到你输入信号中去。它其实是一系列高频增强、加上一些精心设计的谐波失真的组合，来增强你的声音表现力。我们发现它用在人声和木吉他上时会十分好听。这个加强的效果完全是在模拟电路中完成的，并且是参考了传奇的SSL 4000系列主机设计而成（一般情况下会被称为「4K」）。4K可以为你带来很多东西，比如说一种临场感和更具有音乐性的EQ表现，以及为你的声音带来一些模拟味道。你会发现有了4K按钮后，一切都变得更刺激了一些！

4K是对于SSL 4000系列主机的一个缩写。4000系列主机是生产于1978年至2003年间的一套设备，并被广泛认为是历史上特别具有地位的一套机器，因为它们的声音、灵活度和完备的自动化功能都十分优秀。很多4K主机今天还在服役，比如说Chris Lord-Alge（Green Day,Muse,Keith Urban），Andy Wallace（Biffy Clyro, Linkin Park,Coldplay）和Alan Moulder（The Killers, Foo Fighters, Them Crooked Vultures）

监听部分

这个章节描述了在监听部件上我们能够找到的控制器。这些控制会影响你从监听设备和耳机中听到的声音。
```

---

## #016 · image · PDF p.6 / 书页 9 · 87 tokens

- chunk_id: `image-0742d295-0016`
- 标题路径: `前控制面板 > Input Channels 输入通道`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.6818
- 关联 chunk: `text-0742d295-0015`
- bbox: p6:[965.4, 67.9, 1154.6, 562.7]
- 图片: image_id=`image_p06_03`，uri=`assets/images/image_p06_03.png`，图题=``
- 前文: Input Channels 输入通道
- 后文: 这个章节我们讨论了通道1上的控制选项。而通道2的控制选项是完全一样的。

![image_p06_03](assets/images/image_p06_03.png)

**content**（87 tokens）：

```text
[图: image_p06_03]
图内文字：CHANNEL 1
+48V
LINE
-10
-20
-30
-40
GAIN
10
LEGACY
4K
前文：Input Channels 输入通道
后文：这个章节我们讨论了通道1上的控制选项。而通道2的控制选项是完全一样的。
```

---

## #017 · text · PDF p.7 / 书页 10 · 312 tokens

- chunk_id: `text-0742d295-0017`
- 标题路径: `前控制面板 > 监听部分`
- 识别信息: extraction=mixed，is_ocr=true，ocr_conf=0.8636
- 关联 chunk: `image-0742d295-0018`
- 与上一块句级重叠: 35 tokens（来自 `text-0742d295-0015`）
- bbox: p7:[35.5, 118.7, 174.8, 129.7]; p7:[35.5, 133.4, 499.9, 144.5]; p7:[294.4, 154.8, 552.8, 465.0]; p7:[35.5, 160.2, 281.1, 227.7]; ... 共 12 处
- 字段: contains_code=false，code_languages=[]，heading_paths=4 个章节路径

**content**（312 tokens）：

```text
这个章节描述了在监听部件上我们能够找到的控制器。这些控制会影响你从监听设备和耳机中听到的声音。

MONITOR MIX（右上角的控制器）

这个控制器直接影响你从监听音箱和耳机中听到的东西。当控制器设定到左边时，你会听到只有来自通道1和2的声音。
[图: image_p07_01]

如果你正在录制一个立体声的输入信号源（比如说一个立体声键盘或者是合成器），按下Stereo按钮，你就可以听到立体声信号。如果你只是在使用一个通道录制（比如说一个人声录制），就确保Stereo按钮没有被按下，不然的话你会听到只有一个耳朵有声音！

当监听控制设置到右边的时候，你只会听到从电脑里出来的USB音频信号，比如说你的媒体播放器或者是你的DAW里出来的声音。

把这个控制旋钮转到INPUT和USB当中的任意一个位置就可以让你听到两边混合的信号。当你需要在没有延迟的情况下录音时，这就非常有用。

绿色USB灯

绿色的灯光表示这个器材成功地获得了来自USB接口的能源

MONITOR LEVEL

这个大的蓝色控制器直接影响OUTPUTS L 和 R到你音箱的信号强度

PHONES

这个旋钮控制耳机的音量
```

---

## #018 · image · PDF p.7 / 书页 10 · 179 tokens

- chunk_id: `image-0742d295-0018`
- 标题路径: `前控制面板 > 监听部分 > MONITOR MIX（右上角的控制器）`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.6667
- 关联 chunk: `text-0742d295-0017`
- bbox: p7:[294.4, 154.8, 552.8, 465.0]
- 图片: image_id=`image_p07_01`，uri=`assets/images/image_p07_01.png`，图题=``
- 前文: 这个控制器直接影响你从监听音箱和耳机中听到的东西。当控制器设定到左边时，你会听到只有来自通道1和2的声音。
- 后文: 如果你正在录制一个立体声的输入信号源（比如说一个立体声键盘或者是合成器），按下Stereo按钮，你就可以听到立体声信号。如果你只是在使用一个通道录制（比如说一个人声录制），就确保Stereo按钮没有被按下，不然的话你会听到只有一个耳朵有声音！

![image_p07_01](assets/images/image_p07_01.png)

**content**（179 tokens）：

```text
[图: image_p07_01]
图内文字：SSL 2
MONITOR MIX
STEREO
USB AUDIO INTERFACE
INPUT
USB
MONITOR LEVEL
PHONES
11
前文：这个控制器直接影响你从监听音箱和耳机中听到的东西。当控制器设定到左边时，你会听到只有来自通道1和2的声音。
后文：如果你正在录制一个立体声的输入信号源（比如说一个立体声键盘或者是合成器），按下Stereo按钮，你就可以听到立体声信号。如果你只是在使用一个通道录制（比如说一个人声录制），就确保Stereo按钮没有被按下，不然的话你会听到只有一个耳朵有声音！
```

---

## #019 · text · PDF p.7 / 书页 11 · 351 tokens

- chunk_id: `text-0742d295-0019`
- 标题路径: `后面板连接`
- 识别信息: extraction=mixed，is_ocr=true，ocr_conf=0.7015
- 关联 chunk: `image-0742d295-0020`
- bbox: p7:[640.9, 111.6, 1151.5, 255.5]; p7:[636.8, 279.0, 889.9, 290.0]; p7:[636.8, 293.7, 1153.9, 333.0]; p7:[665.0, 349.9, 1125.8, 375.7]; ... 共 12 处
- 字段: contains_code=false，code_languages=[]，heading_paths=6 个章节路径

**content**（351 tokens）：

```text
[图: image_p07_02]

1 - INPUTS 1& 2: Combo XLR / 1/4" Jack Input Sockets

这是你可以将你的输入设备插入这台机器的地方。一旦连接上之后，你就可以使用前面板的通道1和通道2控制部件来控制了。combo XLR / 1/4”接口内含有一个XLR接口和一个 1/4”接口。如果你正在连接一个话筒，那么就使用一个XLR线缆。如果你想要连接一个乐器，那么就使用Jack线缆（TS或是TRS接口）

请注意线路信号的信号源只能被连接到Jack接口上。如果你有一个线路信号的设备要输出到XLR上的话，那么就需要使用一个XLR转Jack的线缆来实现连接。

2 - BALANCED LINE OUTPUTS 1& 2: 1/4" TRS Jack Output Sockets

这些输出接口可以被连接到你的监听设备上去，比如说你的有源监听音箱或者是一个一个功放上去。这个接口上的信号强度受到了大的蓝色旋钮的控制。为了得到最佳的表现，使用1/4" TRS接口线缆来连接你的音箱。

3 - PHONES: 1/4" Output Jack

耳机输出，拥有独立的音量控制。

4 - USB 2.0 Port: 'C' Type Connector

从这个接口连接到你电脑的USB接口，使用我们提供的两条USB线缆中的一条即可。

5 - K: Kensington Security Slot

K口可以用来与一个Kensington锁配合使用来保护SSL 2的安全。
```

---

## #020 · image · PDF p.7 / 书页 11 · 45 tokens

- chunk_id: `image-0742d295-0020`
- 标题路径: `后面板连接`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.75
- 关联 chunk: `text-0742d295-0019`
- bbox: p7:[640.9, 111.6, 1151.5, 255.5]
- 图片: image_id=`image_p07_02`，uri=`assets/images/image_p07_02.png`，图题=``
- 前文: 后面板连接
- 后文: 

![image_p07_02](assets/images/image_p07_02.png)

**content**（45 tokens）：

```text
[图: image_p07_02]
图内文字：USB
Solid State Logic
SSL 2
故
OUTPUTS
INPUTS
4
3
2
1
前文：后面板连接
```

---

## #021 · text · PDF p.8–9 / 书页 12–15 · 724 tokens

- chunk_id: `text-0742d295-0021`
- 标题路径: `连接示范`
- 识别信息: extraction=mixed，is_ocr=true，ocr_conf=0.7227
- 关联 chunk: `image-0742d295-0022`, `image-0742d295-0023`, `image-0742d295-0024`, `image-0742d295-0025`, `image-0742d295-0026`, `image-0742d295-0027`
- bbox: p8:[36.6, 64.6, 133.3, 90.8]; p8:[35.4, 101.3, 88.1, 117.8]; p8:[35.5, 126.0, 288.5, 138.3]; p8:[36.0, 148.0, 552.8, 548.7]; ... 共 38 处
- 字段: contains_code=false，code_languages=[]，heading_paths=8 个章节路径

**content**（724 tokens）：

```text
连接示范

连接总览

这组示意图展示了你在使用SSL 2时，后面板上常用的连接选项。
[图: image_p08_01]

这组示意图展示了：

一个话筒插入到INPUT 1中，使用的线缆是XLR。

一把电吉他或电贝斯使用TS接口的线缆插入到INPUT 2中。

监听音箱使用TRS线缆插入到OUTPUT L和OUTPUT R中。

耳机插入到PHONES接口中

一台电脑通过USB 2.0连接到声卡上。

连接你的音箱和耳机

以下示意图展示了你的SSL 2用以连接监听音箱和耳机的地方。它还展示了前面板与后面板之间互相影响的交互。
[图: image_p08_02]

前面板那块大的MONITOR LEVEL控制器会影响平衡TRS输出L和R的音量。我们建议你将你的监听音箱连接到这些接口上去。

前面板的PHONES控制器可以影响到耳机输出的音量。

选择你的输入并设置音量

动圈话筒

使用一根XLR线缆将你的话筒插入到INPUT 1或者INPUT 2中。

在前面板上，确保上方的三个开关（+48V，LINE，HI-Z）都没有打开。

当你弹奏乐器或者唱歌时，提高你的GAIN控制音量，直到你能够稳定地看到3颗绿灯在仪表上闪烁为止。这代表了一个健康的输入音量。偶尔有琥珀色的灯光亮起是ok的，只要你别让红色灯光亮起即可。如果发生了这种情况，你就需要把GAIN控制器调低来避免削波的发生。

按下LEGACY 4K开关来为你的输入信号增添点模拟味，如果你需要的话。
[图: image_p09_01]

电容话筒
[图: image_p09_02]

电容话筒需要幻象电源来驱动。如果你正在使用一个电容话筒的话，你就会需要启动+48开关。LINE和HI-Z需要保持在关闭状态。你会看到顶部的红色灯光闪烁，这表示幻象电源已经启动了。音频信号会保持静音几秒钟时间。一旦幻象电源被打开之后，继续上述的步骤2和步骤3就可以了。

键盘和其他线路信号的信号源
[图: image_p09_03]

把你的键盘或其他线路信号等级的信号源插入到INPUT 1或INPUT 2中。

退回到前面板，确保+48V开关没有打开。

启动LINE按钮

继续步骤2和步骤3即可。

电吉他和贝斯（高阻音源）
[图: image_p09_04]

将你的电吉他或贝斯插入到INPUT 1或INPUT 2当中去。

回到前面板，确保+48V的开关没有被按下。

打开LINE和HI-Z开关。

继续步骤2和步骤3即可。

当录制电吉他或贝斯时，同时打开HI-Z开关和LINE开关来匹配阻抗。这样你可以获得更多高频细节的保留。
```

---

## #022 · image · PDF p.8 / 书页 12 · 82 tokens

- chunk_id: `image-0742d295-0022`
- 标题路径: `连接示范 > 连接总览`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.7143
- 关联 chunk: `text-0742d295-0021`
- bbox: p8:[36.0, 148.0, 552.8, 548.7]
- 图片: image_id=`image_p08_01`，uri=`assets/images/image_p08_01.png`，图题=``
- 前文: 这组示意图展示了你在使用SSL 2时，后面板上常用的连接选项。
- 后文: 这组示意图展示了：

![image_p08_01](assets/images/image_p08_01.png)

**content**（82 tokens）：

```text
[图: image_p08_01]
图内文字：电吉他
话筒
耳机
电脑
Solid State Logic
SSL 2
监听音箱
前文：这组示意图展示了你在使用SSL 2时，后面板上常用的连接选项。
后文：这组示意图展示了：
```

---

## #023 · image · PDF p.8 / 书页 13 · 143 tokens

- chunk_id: `image-0742d295-0023`
- 标题路径: `连接示范 > 连接你的音箱和耳机`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.75
- 关联 chunk: `text-0742d295-0021`
- bbox: p8:[637.8, 130.4, 1154.6, 444.1]
- 图片: image_id=`image_p08_02`，uri=`assets/images/image_p08_02.png`，图题=``
- 前文: 以下示意图展示了你的SSL 2用以连接监听音箱和耳机的地方。它还展示了前面板与后面板之间互相影响的交互。
- 后文: 前面板那块大的MONITOR LEVEL控制器会影响平衡TRS输出L和R的音量。我们建议你将你的监听音箱连接到这些接口上去。

![image_p08_02](assets/images/image_p08_02.png)

**content**（143 tokens）：

```text
[图: image_p08_02]
图内文字：耳机
电脑
FRONT PANEL CONTROLS
Solid State Logic
SSL 2
MONITOR LEVEL
监听音箱
PHONES
前文：以下示意图展示了你的SSL 2用以连接监听音箱和耳机的地方。它还展示了前面板与后面板之间互相影响的交互。
后文：前面板那块大的MONITOR LEVEL控制器会影响平衡TRS输出L和R的音量。我们建议你将你的监听音箱连接到这些接口上去。
```

---

## #024 · image · PDF p.9 / 书页 14 · 105 tokens

- chunk_id: `image-0742d295-0024`
- 标题路径: `连接示范 > 选择你的输入并设置音量 > 动圈话筒`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.7188
- 关联 chunk: `text-0742d295-0021`
- bbox: p9:[36.0, 213.9, 552.8, 566.2]
- 图片: image_id=`image_p09_01`，uri=`assets/images/image_p09_01.png`，图题=``
- 前文: 按下LEGACY 4K开关来为你的输入信号增添点模拟味，如果你需要的话。
- 后文: 

![image_p09_01](assets/images/image_p09_01.png)

**content**（105 tokens）：

```text
[图: image_p09_01]
图内文字：STEP2
STEP1
STEP3
CHANNEL 1
+48V
LINE
HI-Z
+48V
HI-Z
+48V
LINE
HI-Z
-10
-20
-30
-40
GAIN
10
LEGACY
4K
前文：按下LEGACY 4K开关来为你的输入信号增添点模拟味，如果你需要的话。
```

---

## #025 · image · PDF p.9 / 书页 14 · 157 tokens

- chunk_id: `image-0742d295-0025`
- 标题路径: `连接示范 > 选择你的输入并设置音量 > 电容话筒`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.75
- 关联 chunk: `text-0742d295-0021`
- bbox: p9:[35.7, 586.3, 168.1, 737.3]
- 图片: image_id=`image_p09_02`，uri=`assets/images/image_p09_02.png`，图题=``
- 前文: 电容话筒
- 后文: 电容话筒需要幻象电源来驱动。如果你正在使用一个电容话筒的话，你就会需要启动+48开关。LINE和HI-Z需要保持在关闭状态。你会看到顶部的红色灯光闪烁，这表示幻象电源已经启动了。音频信号会保持静音几秒钟时间。一旦幻象电源被打开之后，继续上述的步骤2和步骤3就可以了。

![image_p09_02](assets/images/image_p09_02.png)

**content**（157 tokens）：

```text
[图: image_p09_02]
图内文字：CHANNEL1
+48V
LINE
HI-Z
-10
-20
-30
-40
前文：电容话筒
后文：电容话筒需要幻象电源来驱动。如果你正在使用一个电容话筒的话，你就会需要启动+48开关。LINE和HI-Z需要保持在关闭状态。你会看到顶部的红色灯光闪烁，这表示幻象电源已经启动了。音频信号会保持静音几秒钟时间。一旦幻象电源被打开之后，继续上述的步骤2和步骤3就可以了。
```

---

## #026 · image · PDF p.9 / 书页 15 · 87 tokens

- chunk_id: `image-0742d295-0026`
- 标题路径: `连接示范 > 选择你的输入并设置音量 > 键盘和其他线路信号的信号源`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.8333
- 关联 chunk: `text-0742d295-0021`
- bbox: p9:[637.8, 70.3, 757.3, 229.6]
- 图片: image_id=`image_p09_03`，uri=`assets/images/image_p09_03.png`，图题=``
- 前文: 键盘和其他线路信号的信号源
- 后文: 把你的键盘或其他线路信号等级的信号源插入到INPUT 1或INPUT 2中。

![image_p09_03](assets/images/image_p09_03.png)

**content**（87 tokens）：

```text
[图: image_p09_03]
图内文字：+48V
LINE
HI-Z
-20
-30
-40
前文：键盘和其他线路信号的信号源
后文：把你的键盘或其他线路信号等级的信号源插入到INPUT 1或INPUT 2中。
```

---

## #027 · image · PDF p.9 / 书页 15 · 93 tokens

- chunk_id: `image-0742d295-0027`
- 标题路径: `连接示范 > 选择你的输入并设置音量 > 电吉他和贝斯（高阻音源）`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.8
- 关联 chunk: `text-0742d295-0021`
- bbox: p9:[637.8, 279.0, 753.3, 414.8]
- 图片: image_id=`image_p09_04`，uri=`assets/images/image_p09_04.png`，图题=``
- 前文: 电吉他和贝斯（高阻音源）
- 后文: 将你的电吉他或贝斯插入到INPUT 1或INPUT 2当中去。

![image_p09_04](assets/images/image_p09_04.png)

**content**（93 tokens）：

```text
[图: image_p09_04]
图内文字：CHANNEL 1
+48V
LINE
HI-Z
-20
前文：电吉他和贝斯（高阻音源）
后文：将你的电吉他或贝斯插入到INPUT 1或INPUT 2当中去。
```

---

## #028 · text · PDF p.10 / 书页 16–17 · 756 tokens

- chunk_id: `text-0742d295-0028`
- 标题路径: `连接示范`
- 识别信息: extraction=mixed，is_ocr=true，ocr_conf=0.8234
- 关联 chunk: `image-0742d295-0029`, `image-0742d295-0030`, `image-0742d295-0031`, `image-0742d295-0032`
- 与上一块句级重叠: 37 tokens（来自 `text-0742d295-0021`）
- bbox: p10:[36.7, 67.2, 138.1, 82.0]; p10:[37.9, 90.5, 464.5, 102.8]; p10:[53.8, 118.7, 266.5, 129.7]; p10:[53.8, 133.4, 495.0, 144.5]; ... 共 25 处
- 字段: contains_code=false，code_languages=[]，heading_paths=7 个章节路径

**content**（756 tokens）：

```text
当录制电吉他或贝斯时，同时打开HI-Z开关和LINE开关来匹配阻抗。这样你可以获得更多高频细节的保留。

监听你的输入信号

一旦你正确选择了输入信号源并且有了一个健康的3绿灯指示之后，你就可以开始准备监听你的输入信号了。

首先，确保MONITOR MIX控制器已经转到INPUT一端了。

然后，提升PHONES旋钮就可以在耳机上听到声音。如果你想用监听音箱来听，那么就调高MONITOR LEVEL控制器。

注意！如果你正在使用话筒，那么在使用监听音箱监听的时候要注意不要产生回授。你需要保持一个较低的监听音量，或者使用耳机来操作。
[图: image_p10_01]

如何使用STEREO按钮

如果你正在录制一个单一信号（一个话筒进入一个通道中）或者是两个独立的信号（比如一个话筒在第一个通道上，而另一个吉他在第二个通道上的话），就不要按下STEREO按钮，这样你就可以在声场的中间听见声音。不过，如果你是在输入一个立体声信号，比如说是键盘的左右两侧的话，那么就按下STEREO开关，这样你就可以以立体声模式监听你的信号，你的通道1会被送到左声道而通道2会被送到右边的声道。
[图: image_p10_02]

设置你的DAW以开始录音

现在你选择好了你的输入，设置好了音量并且可以开始监听它们了，是时候开始在DAW中录音了。接下来的几张图片是在Pro Tools | First的界面中截取的，不过其中的一些步骤也同样适用于其他的DAW。请遵循你的DAW用户手册以进行合适的操作。如果你还没有这么做，请确保SSL 2已经在你的DAW中被选择为了音频设备。

设置你的DAW曲目
[图: image_p10_03]

在你的DAW中设置新的音轨。

在DAW的tracks中设置合适的输入：Input 1=Channel 1,input 2=Channel 2

将你需要录制的音轨打开录制按钮

你现在可以点击录音并开始录制了

低延时 - 使用Monitor Mix控制器

对于录制来说，延迟是一个什么样的存在？

延迟，指的是信号从通过整个系统到放出声音之间需要耗费的时间。在录音这种情况下，延迟会对演奏者带来极大的负面影响，因为他们会听到两遍一样的声音，有时候这种延迟会非常明显，这对演奏来说及其有害。

MONITRO MIX控制器主要的一个功用，是给你提供一个在信号进入电脑之前就让你听到信号的一个方法。这样一来，延迟就会被控制在1毫秒之内，这个时间对演奏者来说是理想的。

如何在录音和回放时使用Monitor Mix Control

在录制的时候，你时常会需要平衡在输入音量和回放音量之间进行平衡。

使用MONITOR MIX控制器就可以平衡你所听到的实时输出信号和DAW里的声音。正确地使用这个功能，能让你自己和演奏者都得到一个良好的体验。简单来说，往左边旋转就能听到更多自己的声音，往右边旋转就能听到更多其他音轨的声音。
[图: image_p10_04]
```

---

## #029 · image · PDF p.10 / 书页 16 · 99 tokens

- chunk_id: `image-0742d295-0029`
- 标题路径: `连接示范 > 监听你的输入信号`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.5909
- 关联 chunk: `text-0742d295-0028`
- bbox: p10:[86.2, 197.6, 502.5, 447.6]
- 图片: image_id=`image_p10_01`，uri=`assets/images/image_p10_01.png`，图题=``
- 前文: 注意！如果你正在使用话筒，那么在使用监听音箱监听的时候要注意不要产生回授。你需要保持一个较低的监听音量，或者使用耳机来操作。
- 后文: 

![image_p10_01](assets/images/image_p10_01.png)

**content**（99 tokens）：

```text
[图: image_p10_01]
图内文字：STEP2
SSL 2
MONITORMIX
STEREO
INPUT
USB
MONITOR LEVEL
MONITOR LEVEI
PHONES
11
前文：注意！如果你正在使用话筒，那么在使用监听音箱监听的时候要注意不要产生回授。你需要保持一个较低的监听音量，或者使用耳机来操作。
```

---

## #030 · image · PDF p.10 / 书页 16 · 166 tokens

- chunk_id: `image-0742d295-0030`
- 标题路径: `连接示范 > 监听你的输入信号 > 如何使用STEREO按钮`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.875
- 关联 chunk: `text-0742d295-0028`
- bbox: p10:[368.1, 564.1, 537.9, 681.7]
- 图片: image_id=`image_p10_02`，uri=`assets/images/image_p10_02.png`，图题=``
- 前文: 如果你正在录制一个单一信号（一个话筒进入一个通道中）或者是两个独立的信号（比如一个话筒在第一个通道上，而另一个吉他在第二个通道上的话），就不要按下STEREO按钮，这样你就可以在声场的中间听见声音。不过，如果你是在输入一个立体声信号，比如说是键盘的左右两侧的话，那么就按下STEREO开关，这样你就可以以立体声模式监听你
- 后文: 

![image_p10_02](assets/images/image_p10_02.png)

**content**（166 tokens）：

```text
[图: image_p10_02]
图内文字：MONITOR MIX
STEREO
INPUT
USB
前文：如果你正在录制一个单一信号（一个话筒进入一个通道中）或者是两个独立的信号（比如一个话筒在第一个通道上，而另一个吉他在第二个通道上的话），就不要按下STEREO按钮，这样你就可以在声场的中间听见声音。不过，如果你是在输入一个立体声信号，比如说是键盘的左右两侧的话，那么就按下STEREO开关，这样你就可以以立体声模式监听你的信号，你的通道1会被送到左声道而通道2会被送到右边的声道。
```

---

## #031 · image · PDF p.10 / 书页 17 · 71 tokens

- chunk_id: `image-0742d295-0031`
- 标题路径: `连接示范 > 设置你的DAW以开始录音 > 设置你的DAW曲目`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.5
- 关联 chunk: `text-0742d295-0028`
- bbox: p10:[637.3, 141.7, 754.7, 282.8]
- 图片: image_id=`image_p10_03`，uri=`assets/images/image_p10_03.png`，图题=``
- 前文: 设置你的DAW曲目
- 后文: 在你的DAW中设置新的音轨。

![image_p10_03](assets/images/image_p10_03.png)

**content**（71 tokens）：

```text
[图: image_p10_03]
图内文字：Input 1
Input 2
中
AUTO
auto read
pan
前文：设置你的DAW曲目
后文：在你的DAW中设置新的音轨。
```

---

## #032 · image · PDF p.10 / 书页 17 · 143 tokens

- chunk_id: `image-0742d295-0032`
- 标题路径: `连接示范 > 设置你的DAW以开始录音 > 如何在录音和回放时使用Monitor Mix Control`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.7143
- 关联 chunk: `text-0742d295-0028`
- bbox: p10:[831.2, 535.4, 1154.6, 751.2]
- 图片: image_id=`image_p10_04`，uri=`assets/images/image_p10_04.png`，图题=``
- 前文: 使用MONITOR MIX控制器就可以平衡你所听到的实时输出信号和DAW里的声音。正确地使用这个功能，能让你自己和演奏者都得到一个良好的体验。简单来说，往左边旋转就能听到更多自己的声音，往右边旋转就能听到更多其他音轨的声音。
- 后文: 

![image_p10_04](assets/images/image_p10_04.png)

**content**（143 tokens）：

```text
[图: image_p10_04]
图内文字：实时输入
MONITOR MIX
INPUT
音箱及耳机
来自DAW的声音
MONITOR MIX
INPUT
前文：使用MONITOR MIX控制器就可以平衡你所听到的实时输出信号和DAW里的声音。正确地使用这个功能，能让你自己和演奏者都得到一个良好的体验。简单来说，往左边旋转就能听到更多自己的声音，往右边旋转就能听到更多其他音轨的声音。
```

---

## #033 · text · PDF p.11 / 书页 18–19 · 688 tokens

- chunk_id: `text-0742d295-0033`
- 标题路径: `连接示范`
- 识别信息: extraction=mixed，is_ocr=true，ocr_conf=0.8627
- 关联 chunk: `image-0742d295-0034`, `image-0742d295-0035`, `image-0742d295-0036`
- 与上一块句级重叠: 70 tokens（来自 `text-0742d295-0028`）
- bbox: p11:[35.3, 64.2, 137.0, 82.7]; p11:[367.7, 68.9, 553.9, 369.4]; p11:[35.5, 90.5, 358.1, 116.2]; p11:[35.4, 133.4, 359.4, 158.0]; ... 共 20 处
- 字段: contains_code=false，code_languages=[]，heading_paths=6 个章节路径

**content**（688 tokens）：

```text
使用MONITOR MIX控制器就可以平衡你所听到的实时输出信号和DAW里的声音。正确地使用这个功能，能让你自己和演奏者都得到一个良好的体验。简单来说，往左边旋转就能听到更多自己的声音，往右边旋转就能听到更多其他音轨的声音。

听到了两个声音？
[图: image_p11_01]

当使用MONITOR MIX去监听自己的声音时，你会需要静音掉你DAW里那轨录制的声音，这样一来你就不会听到两个声音一起响了。

当你想要听到你刚录制的东西时，你会需要解除那轨声音的限制，这样才能听到你想要的声音。

这块区域我们故意留白

DAW缓冲大小
[图: image_p11_02]

有时候，你也许会需要改变缓冲大小的设置。缓冲大小是你的缓冲数据在被处理之前可存储的量，缓冲数据越大，DAW就需要更多的时间去处理输入进来的音频，缓冲数据越小，DAW就需要更少的时间来处理输入进来的音频。

通常来说，更高的缓冲大小（256个样本或更多）会为你带来更高的可承受内容量。当你的DAW开始经常报错或者发出噪音时，你就知道你需要提高你的缓冲区大小了。

如果你想要更小的延迟，更小的缓冲池大小是你应该选择的。比如说，如果你想要在插入的电吉他上挂一个箱模（例如Native Instruments的Guitar Rig Player），并且想要听到这个经过处理的声音的话，就该这么办。
[图: image_p11_03]

采样率

采样率是什么意思？

所有经过你的SSL 2 USB音频界面的信号都需要在模拟信号和数字信号之间进行转换。采样率是一种用来表示数字信号以多快的频率对音频进行采样的一个指标，或者它将数字信号转换成模拟信号并输送到你的扬声器和耳机的。

你的DAW最常用的采样率是44.1kHz，这意味着模拟信号每秒钟会被采样44100次。SSL 2支持所有主流的采样率，包括44.1 kHz,48 kHz，88.2 kHz,96 kHz, 176.4 kHz 和 192 kHz。

我需要变更采样率吗？

在这本用户手册中我们并不讨论高采样率的优点和缺点，最常用的采样率是44.1kHz和48kHz，所以从这个设置开始是不错的选择。

提升采样率的一个考量是它可以降低你总体的延迟，所以如果你需要监听一个吉他箱模或者是很多模拟乐器的话，就可以考虑。可是，代价是它会需要电脑处理更多数据量，所以对硬盘的转速会是一个更大的负担。

我要如何改变采样率？

你可以在你的DAW里实现这个操作。有些DAW允许你改变采样率- Ableton Live Lite就可以。有些软件会需要你在创建文件时就去设定采样率，比如说Pro Tools | First。
```

---

## #034 · image · PDF p.11 / 书页 18 · 122 tokens

- chunk_id: `image-0742d295-0034`
- 标题路径: `连接示范 > 听到了两个声音？`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.5962
- 关联 chunk: `text-0742d295-0033`
- bbox: p11:[367.7, 68.9, 553.9, 369.4]
- 图片: image_id=`image_p11_01`，uri=`assets/images/image_p11_01.png`，图题=`录制音轨静音中`
- 前文: 听到了两个声音？
- 后文: 当使用MONITOR MIX去监听自己的声音时，你会需要静音掉你DAW里那轨录制的声音，这样一来你就不会听到两个声音一起响了。

![image_p11_01](assets/images/image_p11_01.png)

**content**（122 tokens）：

```text
[图: image_p11_01]
图题：录制音轨静音中
图内文字：Input 1
Input 2
no input
Out 1-2
AUTO
autio read
auto read
pan
12
20-
15
25-
20
30
0.0
VOCAL
GUITAR
Cllck
Drums
前文：听到了两个声音？
后文：当使用MONITOR MIX去监听自己的声音时，你会需要静音掉你DAW里那轨录制的声音，这样一来你就不会听到两个声音一起响了。
```

---

## #035 · image · PDF p.11 / 书页 18 · 163 tokens

- chunk_id: `image-0742d295-0035`
- 标题路径: `连接示范 > DAW缓冲大小`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.5
- 关联 chunk: `text-0742d295-0033`
- bbox: p11:[349.8, 415.8, 549.9, 554.5]
- 图片: image_id=`image_p11_02`，uri=`assets/images/image_p11_02.png`，图题=`Pro Tools | First 提供了’录音’（小缓冲区）或’回放’（更大的缓冲区）`
- 前文: DAW缓冲大小
- 后文: 有时候，你也许会需要改变缓冲大小的设置。缓冲大小是你的缓冲数据在被处理之前可存储的量，缓冲数据越大，DAW就需要更多的时间去处理输入进来的音频，缓冲数据越小，DAW就需要更少的时间来处理输入进来的音频。

![image_p11_02](assets/images/image_p11_02.png)

**content**（163 tokens）：

```text
[图: image_p11_02]
图题：Pro Tools | First 提供了’录音’（小缓冲区）或’回放’（更大的缓冲区）
图内文字：Playback Engine
Playback Engino：
SSL 2
Sample Rate: 44.1 kHz
Optim ze Engine for：
Record
Playback
前文：DAW缓冲大小
后文：有时候，你也许会需要改变缓冲大小的设置。缓冲大小是你的缓冲数据在被处理之前可存储的量，缓冲数据越大，DAW就需要更多的时间去处理输入进来的音频，缓冲数据越小，DAW就需要更少的时间来处理输入进来的音频。
```

---

## #036 · image · PDF p.11 / 书页 18 · 147 tokens

- chunk_id: `image-0742d295-0036`
- 标题路径: `连接示范 > DAW缓冲大小`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.5
- 关联 chunk: `text-0742d295-0033`
- bbox: p11:[329.4, 587.8, 574.2, 740.6]
- 图片: image_id=`image_p11_03`，uri=`assets/images/image_p11_03.png`，图题=`Ableton Live Lite中将Example设置到256 Samples`
- 前文: 如果你想要更小的延迟，更小的缓冲池大小是你应该选择的。比如说，如果你想要在插入的电吉他上挂一个箱模（例如Native Instruments的Guitar Rig Player），并且想要听到这个经过处理的声音的话，就该这么办。
- 后文: 

![image_p11_03](assets/images/image_p11_03.png)

**content**（147 tokens）：

```text
[图: image_p11_03]
图题：Ableton Live Lite中将Example设置到256 Samples
图内文字：Feel
Driver Iype
Audic Input Device
Phus-Ins
Record
7.87 ms
Output Latoncy
Licenses
Mainlenance
Driver Error Compensation
0.00
Overal Latency
前文：如果你想要更小的延迟，更小的缓冲池大小是你应该选择的。比如说，如果你想要在插入的电吉他上挂一个箱模（例如Native Instruments的Guitar Rig Player），并且想要听到这个经过处理的声音的话，就该这么办。
```

---

## #037 · text · PDF p.11 / 书页 19 · 174 tokens

- chunk_id: `text-0742d295-0037`
- 标题路径: `SSL USB 控制面板（仅Windows）`
- 识别信息: extraction=mixed，is_ocr=true，ocr_conf=0.8125
- 关联 chunk: `image-0742d295-0038`
- bbox: p11:[636.8, 356.1, 1006.0, 379.4]; p11:[636.8, 387.9, 1153.9, 412.4]; p11:[638.1, 433.2, 689.4, 449.2]; p11:[636.8, 457.7, 1153.9, 496.9]; ... 共 5 处
- 字段: contains_code=false，code_languages=[]，heading_paths=2 个章节路径

**content**（174 tokens）：

```text
SSL USB 控制面板（仅Windows）

如果你是在Windows平台上工作，并且已经安装了USB音频驱动，你会注意到SSL USB Control Panel也会被安装到你的电脑上。这个控制面板会报告一些数据，比如说采样率和缓冲区大小。请注意采样率和缓冲区都会被你的DAW所控制。

安全模式

你在SSL USB控制面板里面还能执行一项操作就是可以勾选一个叫做安全模式的东西。安全模式默认是勾上的，不过也可以不勾选，不勾选安全模式会减少总体的延迟量，如果你希望得到一个最低的延迟的话，这个会有用。不过，不勾选这个选项可能会造成意外的杂音情况。
[图: image_p11_04]
```

---

## #038 · image · PDF p.11 / 书页 19 · 174 tokens

- chunk_id: `image-0742d295-0038`
- 标题路径: `SSL USB 控制面板（仅Windows） > 安全模式`
- 识别信息: extraction=embedded_image_plus_ocr_text，is_ocr=true，ocr_conf=0.5
- 关联 chunk: `text-0742d295-0037`
- bbox: p11:[870.3, 547.0, 1150.8, 748.5]
- 图片: image_id=`image_p11_04`，uri=`assets/images/image_p11_04.png`，图题=``
- 前文: 你在SSL USB控制面板里面还能执行一项操作就是可以勾选一个叫做安全模式的东西。安全模式默认是勾上的，不过也可以不勾选，不勾选安全模式会减少总体的延迟量，如果你希望得到一个最低的延迟的话，这个会有用。不过，不勾选这个选项可能会造成意外的杂音情况。
- 后文: 

![image_p11_04](assets/images/image_p11_04.png)

**content**（174 tokens）：

```text
[图: image_p11_04]
图内文字：Buffer Settings Info
Status
About
Prefemed ASIO Buffer Size
32samples
口 Safe Mode
ASIO Status
Cument Sample Rate: 48000 Hz
Input Latency: 104 samples （2.17 ms）
Output Latency: 72 samples （1.50ms）
ASIO not active
前文：你在SSL USB控制面板里面还能执行一项操作就是可以勾选一个叫做安全模式的东西。安全模式默认是勾上的，不过也可以不勾选，不勾选安全模式会减少总体的延迟量，如果你希望得到一个最低的延迟的话，这个会有用。不过，不勾选这个选项可能会造成意外的杂音情况。
```

---

## #039 · text · PDF p.12 / 书页 20 · 101 tokens

- chunk_id: `text-0742d295-0039`
- 标题路径: `技术参数`
- 识别信息: extraction=live_text，is_ocr=false
- bbox: p12:[36.0, 63.5, 140.0, 93.5]; p12:[36.3, 101.2, 111.9, 117.5]; p12:[36.0, 126.4, 256.5, 191.4]
- 字段: contains_code=false，code_languages=[]，heading_paths=2 个章节路径

**content**（101 tokens）：

```text
技术参数

音频性能参数

除非有另加说明，不然均是在以下测试环境中测出：采样率: 48kHz, 频宽: 20 Hz to 20 kHz
检测设备输出阻抗: 40 Ω (20 Ω unbalanced)
检测设备输入阻抗: 200 kΩ (100 kΩ unbalanced)
除另有说明外，所有的参数均有±0.5dB 或 5%的宽容度
```

---

## #040 · table · PDF p.12 / 书页 20 · 274 tokens

- chunk_id: `table-0742d295-0040`
- 标题路径: `技术参数 > 音频性能参数 > 话筒输入`
- 识别信息: extraction=live_text_table，is_ocr=false
- bbox: p12:[36.0, 231.1, 553.8, 333.0]
- 表格: table_id=`table_p12_01`，表题=`话筒输入`，行数=7，part 1/1
- 原表 HTML 已存于 JSON；截图: `assets/tables/table_p12_01.png`

![table_p12_01](assets/tables/table_p12_01.png)

**content**（274 tokens）：

```text
[表: table_p12_01]
表题：话筒输入
说明：除非有另加说明，不然均是在以下测试环境中测出：采样率: 48kHz, 频宽: 20 Hz to 20 kHz
检测设备输出阻抗: 40 Ω (20 Ω unbalanced)
检测设备输入阻抗: 200 kΩ (100 kΩ unbalanced)
除另有说明外，所有的参数均有±0.5dB 或 5%的宽容度
行数据：
- 参数：频率响应 | 值：± 0.1 dB
- 参数：动态范围（A类负载） | 值：110.5 dB
- 参数：THD+N (@ 1kHz) | 值：< 0.0015 % @ -8 dBFS, < 0.005 % @ -1 dBFS
- 参数：EIN (A类负载, 150 Ω termination) | 值：-130.5 dBu
- 参数：最大输入音量 | 值：+5.5 dBu
- 参数：增益范围 | 值：62 dB
- 参数：输入阻抗 | 值：1.2 kΩ
```

---

## #041 · table · PDF p.12 / 书页 20 · 154 tokens

- chunk_id: `table-0742d295-0041`
- 标题路径: `技术参数 > 音频性能参数 > 线路输入`
- 识别信息: extraction=live_text_table，is_ocr=false
- bbox: p12:[36.0, 378.9, 553.8, 466.2]
- 表格: table_id=`table_p12_02`，表题=`线路输入`，行数=6，part 1/1
- 原表 HTML 已存于 JSON；截图: `assets/tables/table_p12_02.png`

![table_p12_02](assets/tables/table_p12_02.png)

**content**（154 tokens）：

```text
[表: table_p12_02]
表题：线路输入
行数据：
- 参数：频率响应 | 值：± 0.05 dB
- 参数：动态范围（A类负载） | 值：110.5 dB
- 参数：THD+N (@ 1kHz) | 值：< 0.0015 % @ -8 dBFS, < 0.005 % @ -1 dBFS
- 参数：最大输入音量 | 值：+24 dBu
- 参数：增益范围 | 值：62 dB
- 参数：输入阻抗 | 值：10 kΩ
```

---

## #042 · table · PDF p.12 / 书页 20 · 156 tokens

- chunk_id: `table-0742d295-0042`
- 标题路径: `技术参数 > 音频性能参数 > 乐器输入`
- 识别信息: extraction=live_text_table，is_ocr=false
- bbox: p12:[36.0, 512.1, 553.8, 599.3]
- 表格: table_id=`table_p12_03`，表题=`乐器输入`，行数=6，part 1/1
- 原表 HTML 已存于 JSON；截图: `assets/tables/table_p12_03.png`

![table_p12_03](assets/tables/table_p12_03.png)

**content**（156 tokens）：

```text
[表: table_p12_03]
表题：乐器输入
行数据：
- 参数：频率响应 | 值：± 0.05 dB
- 参数：动态范围（A类负载） | 值：110.5 dB
- 参数：THD+N (@ 1kHz) | 值：< 0.0015 % @ -8 dBFS, < 0.005 % @ -1 dBFS
- 参数：最大输入音量 | 值：+15 dBu
- 参数：增益范围 | 值：62 dB
- 参数：输入阻抗 | 值：1 MΩ
```

---

## #043 · table · PDF p.12 / 书页 20 · 146 tokens

- chunk_id: `table-0742d295-0043`
- 标题路径: `技术参数 > 音频性能参数 > 监听输出（平衡）`
- 识别信息: extraction=live_text_table，is_ocr=false
- bbox: p12:[36.0, 645.3, 553.8, 717.9]
- 表格: table_id=`table_p12_04`，表题=`监听输出（平衡）`，行数=5，part 1/1
- 原表 HTML 已存于 JSON；截图: `assets/tables/table_p12_04.png`

![table_p12_04](assets/tables/table_p12_04.png)

**content**（146 tokens）：

```text
[表: table_p12_04]
表题：监听输出（平衡）
行数据：
- 参数：频率响应 | 值：± 0.05 dB
- 参数：动态范围（A类负载） | 值：112 dB
- 参数：THD+N (@ 1kHz) | 值：< 0.0012% @ -8 dBFS, < 0.002 % @ -1 dBFS
- 参数：最大输入音量 | 值：+12.5 dBu
- 参数：输出阻抗 | 值：1 Ω
```

---

## #044 · table · PDF p.12 / 书页 21 · 140 tokens

- chunk_id: `table-0742d295-0044`
- 标题路径: `技术参数 > 音频性能参数 > 耳机输出`
- 识别信息: extraction=live_text_table，is_ocr=false
- bbox: p12:[637.8, 84.2, 1155.6, 156.9]
- 表格: table_id=`table_p12_05`，表题=`耳机输出`，行数=5，part 1/1
- 原表 HTML 已存于 JSON；截图: `assets/tables/table_p12_05.png`

![table_p12_05](assets/tables/table_p12_05.png)

**content**（140 tokens）：

```text
[表: table_p12_05]
表题：耳机输出
行数据：
- 参数：频率响应 | 值：± 0.05 dB
- 参数：动态范围（A类负载） | 值：111 dB
- 参数：THD+N (@ 1kHz) | 值：< 0.0015% @ -8 dBFS, < 0.0020% @ -1 dBFS
- 参数：最大输入音量 | 值：+10 dBu
- 参数：输出阻抗 | 值：10 Ω
```

---

## #045 · table · PDF p.12 / 书页 21 · 170 tokens

- chunk_id: `table-0742d295-0045`
- 标题路径: `技术参数 > 音频性能参数 > 数字音频`
- 识别信息: extraction=live_text_table，is_ocr=false
- bbox: p12:[637.8, 200.8, 1155.6, 291.1]
- 表格: table_id=`table_p12_06`，表题=`数字音频`，行数=5，part 1/1
- 原表 HTML 已存于 JSON；截图: `assets/tables/table_p12_06.png`

![table_p12_06](assets/tables/table_p12_06.png)

**content**（170 tokens）：

```text
[表: table_p12_06]
表题：数字音频
行数据：
- 参数：支持的采样率 | 值：44.1 kHz, 48 kHz, 88.2 kHz, 96 kHz, 176.4 kHz, 192 kHz
- 参数：时钟源 | 值：内置
- 参数：USB | 值：USB 2.0
- 参数：低延迟监听控制 | 值：输入到输出: < 1ms
- 参数：Roundtrip 延迟（96 kHz） | 值：Windows 10, Reaper: < 4ms (Safe Mode Off); Mac OS, Reaper: < 5.2ms
```

---

## #046 · table · PDF p.12 / 书页 21 · 150 tokens

- chunk_id: `table-0742d295-0046`
- 标题路径: `技术参数 > 音频性能参数 > 物理接口 > 模拟输入1和2`
- 识别信息: extraction=live_text_table，is_ocr=false
- bbox: p12:[637.8, 357.5, 1155.6, 433.8]
- 表格: table_id=`table_p12_07`，表题=`模拟输入1和2`，行数=5，part 1/1
- 原表 HTML 已存于 JSON；截图: `assets/tables/table_p12_07.png`

![table_p12_07](assets/tables/table_p12_07.png)

**content**（150 tokens）：

```text
[表: table_p12_07]
表题：模拟输入1和2
行数据：
- 参数：接口 | 值：后面板的XLR Combo接口，支持话筒/线路/乐器
- 参数：输入增益控制 | 值：通过前面板
- 参数：话筒/线路/乐器切换 | 值：通过前面板开关
- 参数：幻象电源 | 值：通过前面板开关
- 参数：传奇的4K增强按钮 | 值：通过前面板开关
```

---

## #047 · table · PDF p.12 / 书页 21 · 181 tokens

- chunk_id: `table-0742d295-0047`
- 标题路径: `技术参数 > 音频性能参数 > 物理接口 > 模拟输出`
- 识别信息: extraction=live_text_table，is_ocr=false
- bbox: p12:[637.8, 479.7, 1155.6, 570.5]
- 表格: table_id=`table_p12_08`，表题=`模拟输出`，行数=6，part 1/1
- 原表 HTML 已存于 JSON；截图: `assets/tables/table_p12_08.png`

![table_p12_08](assets/tables/table_p12_08.png)

**content**（181 tokens）：

```text
[表: table_p12_08]
表题：模拟输出
行数据：
- 参数：接口 | 值：1/4" (6.35 mm) TRS 接口（后面板）
- 参数：立体声耳机输出 | 值：1/4" (6.35 mm) TRS 接口（后面板）
- 参数：监听输出L/R音量控制 | 值：通过前面板开关
- 参数：监听混合输入 - USB | 值：通过前面板开关
- 参数：监听混合 - 立体声输入 | 值：通过前面板开关
- 参数：耳机音量控制 | 值：通过前面板开关
```

---

## #048 · table · PDF p.13 / 书页 22 · 80 tokens

- chunk_id: `table-0742d295-0048`
- 标题路径: `技术参数 > 音频性能参数 > 后面板其他接口`
- 识别信息: extraction=live_text_table，is_ocr=false
- bbox: p13:[36.0, 82.9, 553.8, 115.6]
- 表格: table_id=`table_p13_01`，表题=`后面板其他接口`，行数=2，part 1/1
- 原表 HTML 已存于 JSON；截图: `assets/tables/table_p13_01.png`

![table_p13_01](assets/tables/table_p13_01.png)

**content**（80 tokens）：

```text
[表: table_p13_01]
表题：后面板其他接口
行数据：
- 参数：USB | 值：1 x USB 2.0, 'C' Type Connector
- 参数：Kensington 安全接口 | 值：1 x K-Slot
```

---

## #049 · table · PDF p.13 / 书页 22 · 103 tokens

- chunk_id: `table-0742d295-0049`
- 标题路径: `技术参数 > 音频性能参数 > 前面板LED灯`
- 识别信息: extraction=live_text_table，is_ocr=false
- bbox: p13:[36.0, 161.5, 553.8, 205.1]
- 表格: table_id=`table_p13_02`，表题=`前面板LED灯`，行数=3，part 1/1
- 原表 HTML 已存于 JSON；截图: `assets/tables/table_p13_02.png`

![table_p13_02](assets/tables/table_p13_02.png)

**content**（103 tokens）：

```text
[表: table_p13_02]
表题：前面板LED灯
行数据：
- 参数：输入监控 | 值：每个通道 - 3 x 绿色, 1 x 琥珀色, 1 x 红色
- 参数：传奇的4K模拟增强 | 值：每个通道 - 1 x 红色
- 参数：USB供电 | 值：1 x 绿色
```

---

## #050 · table · PDF p.13 / 书页 22 · 115 tokens

- chunk_id: `table-0742d295-0050`
- 标题路径: `技术参数 > 音频性能参数 > 重量&长宽高`
- 识别信息: extraction=live_text_table，is_ocr=false
- bbox: p13:[36.0, 251.1, 553.8, 309.3]
- 表格: table_id=`table_p13_03`，表题=`重量&长宽高`，行数=4，part 1/1
- 原表 HTML 已存于 JSON；截图: `assets/tables/table_p13_03.png`

![table_p13_03](assets/tables/table_p13_03.png)

**content**（115 tokens）：

```text
[表: table_p13_03]
表题：重量&长宽高
行数据：
- 参数：宽 x 深 x 高 | 值：234mm x 157mm x 70mm (including knob heights)
- 参数：重量 | 值：880g
- 参数：包装三维 | 值：265mm x 198 x 104mm
- 参数：包装重量 | 值：1.18kg
```

---

## #051 · text · PDF p.13 / 书页 22 · 38 tokens

- chunk_id: `text-0742d295-0051`
- 标题路径: `问题帮助 & FAQ`
- 识别信息: extraction=live_text，is_ocr=false
- bbox: p13:[36.0, 369.8, 214.5, 397.8]; p13:[36.0, 404.6, 324.0, 428.6]
- 字段: contains_code=false，code_languages=[]，heading_paths=1 个章节路径

**content**（38 tokens）：

```text
问题帮助 & FAQ

你可以在以下网址中查看到客户们频繁遇到的问题并联系到我们的客服：www.solidstatelogic.com/support
```

---

## #052 · text · PDF p.13 / 书页 23 · 572 tokens

- chunk_id: `text-0742d295-0052`
- 标题路径: `重要的安全提示`
- 识别信息: extraction=ocr_vector_outline，is_ocr=true，ocr_conf=0.8173
- bbox: p13:[638.1, 64.7, 805.5, 89.3]; p13:[636.8, 96.7, 701.6, 107.7]; p13:[655.2, 111.2, 709.0, 121.2]; p13:[655.1, 124.6, 709.0, 136.0]; ... 共 26 处
- 字段: contains_code=false，code_languages=[]，heading_paths=6 个章节路径

**content**（572 tokens）：

```text
重要的安全提示

通常的安全提示

阅读这些说明

保存这些说明

对所有警告保持警惕

遵循指示

不要在水源旁边使用

只用干步清洁

不要在热源附近使用。

在发生雷击或长时间不使用时拔掉电源。

根据厂商的指示进行安装。

只使用厂商推荐的配件。

只向具有自制的服务点寻求服务。当设备收到损害时，你需要寻求售后的帮助，比如说有液体进入到设备当中去，或者设备暴露在了雨水中等。

不要改装这个器材，可能会导致性能、安全性上的问题。

确保线缆上没有污渍，确保线缆不会被踩踏、拔除或绊倒他人。

SSL不接受由未经授权的服务导致的问题的处理事项。

警告：为了防止可能的听力损害，不要长时间高音量地进行聆听。作为一项检查声音是否过响的技巧，你可以在带着耳机的时候说话，听听是否还能听见自己说话的声音。

欧洲合格认证

SSL 2 and SSL 2+具备欧洲合格认证。请注意，SSL设备提供的任何电缆都可能在两端安装铁氧体环，且符合现行规定，请勿擅自移除。

电磁兼容

EN 55032:2015, Environment: Class B, EN 55103-2:2009, Environments: E1 - E4.

音频输入和输出端口是屏蔽电缆端口，与它们的任何连接都应使用编织屏蔽电缆和金属连接器外壳进行，以在电缆屏蔽层和设备之间提供低阻抗连接。

RoHS 相关信息

SSL 以及所生产的产品符合欧盟《危害性物质限制指令》（ROHS 2011/65/EU）及加州法律中涉及ROHS的有关章节：《健康与安全守则》第25214.10、25214.10.2、58012条，以及《公共资源守则》第42475.2节。

关于欧盟用户处理废电子电机设备指令的说明

本产品及其外包装上出现左图所示标志，表明本产品不得与其他垃圾一起处置。使用者有责任将废弃产品弃置于指定的回收地点，以回收指定电器及电子设备。在弃置本产品时，将其分开收集和循环再造，有助节约自然资源，并确保废弃产品能以保护人类健康和环境的方式循环再造。如需获得更多有关在何处放置废弃产品以供循环再造的更多信息，请联络当地市政管理有关部门、居民垃圾回收处理部门或联系经销商。
```

---

## #053 · text · PDF p.14 / 书页 24 · 443 tokens

- chunk_id: `text-0742d295-0053`
- 标题路径: `重要的安全提示`
- 识别信息: extraction=ocr_vector_outline，is_ocr=true，ocr_conf=0.8045
- 与上一块句级重叠: 38 tokens（来自 `text-0742d295-0052`）
- bbox: p14:[35.5, 67.2, 135.7, 78.3]; p14:[35.5, 95.5, 552.5, 135.8]; p14:[52.6, 151.7, 481.6, 162.8]; p14:[52.6, 165.2, 552.5, 191.0]; ... 共 11 处
- 字段: contains_code=false，code_languages=[]，heading_paths=3 个章节路径

**content**（443 tokens）：

```text
如需获得更多有关在何处放置废弃产品以供循环再造的更多信息，请联络当地市政管理有关部门、居民垃圾回收处理部门或联系经销商。

美国联邦通信委员会认证

根据联邦通讯委员会第15部分规定，经测试，本产品符合A类数码设备的生产标准。该规定旨在保证当本产品在商业环境中运行时，能够有效提供对有害干扰的合理保护。本设备产生、使用并能辐射射频能量，如不按照说明书安装使用，可能对无线电通信造成有害干扰。在住宅中使用本设备可能会造成有害干扰，一旦发生，用户将有责任纠正干扰。

切勿擅自改装本产品！本产品在按照《安装手册》的说明进行安装的条件下，满足美国联邦通信委员会要求。

重要：本产品仅在使用优质屏蔽电缆的条件下符合美国联邦通信委员会要求。如果不使用高质量的屏蔽电缆，或不遵守安装说明，可能会对无线电和电视等设备造成磁干扰，并使您的在美国使用本产品的授权无效。

根据联邦通讯委员会第15部分规定，经测试，本产品符合A类数码设备的生产标准。该规定旨在保证当本产品在商业环境中运行时，能够有效提供对有害干扰的合理保护。本设备产生、使用并能辐射射频能量，如不按照说明书安装使用，可能对无线电通信造成有害干扰。在住宅中使用本设备可能会造成有害干扰，一旦发生，用户将有责任纠正干扰。

加拿大工业标准认证

此B类数字设备符合加拿大ICES-003的要求。符合加拿大国家标准NMB-003的要求。

基于海拔不超过2000m的设备评估。如果设备在超过2000m的高度上操作，则可能存在潜在的安全隐患。

仅根据温带气候条件评估仪器。如果设备在热带气候条件下运行，可能会存在一些潜在的安全隐患。

环境

气温：
操作：+1 to 40°C
保存：-20 to 50°C
```

---
