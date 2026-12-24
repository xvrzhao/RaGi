# RAG 分块预览（人工核对用）

- 源文件：`KSM137-user-guide.pdf`
- doc_id：`be6c423316c8360620261f6c815eb3957ad1d5e5c62393adb82a4f86ad22c05e`
- 解析器版本：`1.0.0`
- 分块数量：text 15 / table 5 / image 7，共 27
- Tokenizer：`BAAI/bge-m3`（token 数按 embedding_text = 标题路径 + 内容 计算）
- 分块参数：目标 500–800 tokens，硬上限 8192，过小阈值 100，重叠 10%
- 说明：正文来自 PDF 活字文本层；页码 1（封面）和 2（目录）不入库；`[表: {chunk_id}]` / `[图: {chunk_id}]` 是原位占位符，对应独立 chunk。
- 校验结果：通过

---

## #000 · text · PDF p.3 · 139 tokens

- chunk_id: `text-be6c4233-0000`
- 标题路径: `简要说明`
- 字段: contains_code=false，code_languages=[]

**content**（139 tokens）：

```text
简要说明

KSM137 是一款高级的前端方向拾音电容话筒，它采用心形指向性拾音模式，特别适用于关键的录音棚录音应用和现场演出。它配备的不带无变压器的 A 类离散前置放大器，能够捕获转瞬即逝的声音，三档位的可切换衰减功能和低切滤波器可以处理极高的声压级 (SPL) 和控制低频响应。KSM137 功能丰富，坚固耐用，精密可靠，是现场演出和录音棚应用场合的最佳选择。
```

---

## #001 · text · PDF p.3 · 187 tokens

- chunk_id: `text-be6c4233-0001`
- 标题路径: `功能部件`
- 字段: contains_code=false，code_languages=[]

**content**（187 tokens）：

```text
功能部件

• 极其稳定的心形指向性拾音模式
• 2.5 微米超薄 24K 镀金轻质 Mylar 振膜可获得出色的瞬态响应
• 不带变压器的 A 类离散前置放大器，具有音质透明、超高速瞬态相应、无交叉失真、极小的谐波失真和互调失真的特点
• 采用了包括镀金内外接头在内的高质量电子元件
• 次声波滤波器可以消除因机械振动引起的的低频噪声（低于 17 赫兹）
• 三档位（0 dB、15 dB 和 25 dB）衰减开关可以处理极高的声压级
• 三档位低频滤波开关可以降低支架振动噪声并抵消近讲效应
```

---

## #002 · text · PDF p.3 · 77 tokens

- chunk_id: `text-be6c4233-0002`
- 标题路径: `性能特性`
- 字段: contains_code=false，code_languages=[]

**content**（77 tokens）：

```text
性能特性

• 极为均匀的指向性响应
• 宽广的频率响应
• 自身噪声极低
• 出色的低频重现
• 能够耐受高 SPL
• 高输出电平
• 无交越失真
• 具有极为出色的共模抑制和射频干扰 (RFI) 抑制特性
```

---

## #003 · text · PDF p.3 · 68 tokens

- chunk_id: `text-be6c4233-0003`
- 标题路径: `型号变化`
- 字段: contains_code=false，code_languages=[]

**content**（68 tokens）：

```text
型号变化

此话筒可以通过立体声对 (KSM137/SL STEREO) 的方式购买。除了标准附件外，立体声配对话筒套装还包括一个立体声话筒夹(A27M)，用于在一个话筒夹上安装两个话筒。
```

---

## #004 · text · PDF p.3–4 · 134 tokens

- chunk_id: `text-be6c4233-0004`
- 标题路径: `应用`
- 字段: contains_code=false，code_languages=[]

**content**（134 tokens）：

```text
应用

• 鼓和木管乐器
• 管弦乐队、合唱班和管乐团
• 在鼓和打击乐上方拾音
• 对钢琴、吉他、小提琴、鼓和打击乐等非电声乐器的近距离拾音
• 低音大提琴和底鼓等低音乐器
• 吉他和贝司音箱
• 人声与演讲
• 室内环境

注意：声音质量很大程度上受到话筒位置和房间声学特征的影响。在特定应用场合，您需要调整话筒位置和室内布置才能获得最佳整体音效。
```

---

## #005 · text · PDF p.4 · 93 tokens

- chunk_id: `text-be6c4233-0005`
- 标题路径: `电源要求`
- 字段: contains_code=false，code_languages=[]

**content**（93 tokens）：

```text
电源要求

本话筒需要配备幻像电源，并最好使用 48 伏直流电源 (IEC-61938)。但是，轻微的降低动态余量，並且电源的电压降低幅度没有超过 11 伏，话筒也可正常工作。

大多数现代混音器都能够提供幻像电源。必须使用平衡式话筒缆线：XLR 到 XLR。
```

---

## #006 · text · PDF p.4 · 88 tokens

- chunk_id: `text-be6c4233-0006`
- 标题路径: `话筒固定`
- 字段: contains_code=false，code_languages=[]

**content**（88 tokens）：

```text
话筒固定

使用随附的话筒地面支架或立架来固定。如需了解安装选项，请访问 www.shure.com：

• 如需减少对不必要低频机械振动的拾取，请使用减震固定架。
• 对于立体声应用，使用可选的 Shure A27M 立体声话筒转接器。
```

---

## #007 · text · PDF p.4–5 · 202 tokens

- chunk_id: `text-be6c4233-0007`
- 标题路径: `选择低频响应`
- 关联 chunk: `image-be6c4233-0008`
- 字段: contains_code=false，code_languages=[]

**content**（202 tokens）：

```text
选择低频响应

话筒背面的三档开关可供使用者调节低频响应。使用可切换式低切滤波器可以降低背景噪声并抵消近讲效应。

平坦响应：可在大多数应用场合提供最自然的声音。

低频滤波：可提供 80 赫兹下，每倍频程 18 dB 的频率截止。有助于降低加热装置或空调系统发出的低频室内噪声和地板震动引起的噪声。还可以使用该设置补偿近讲效应，或减少可能导致乐器声低沉或浑浊的低频。

低频滚降。可提供 115 赫兹下每倍频程 6 dB 的低频滚降。可以用它来补偿近讲效应，或减少使乐器声变得低沉或浑浊的低频。
[图: image-be6c4233-0008]
```

---

## #008 · image · PDF p.5 · 102 tokens

- chunk_id: `image-be6c4233-0008`
- 标题路径: `选择低频响应`
- 关联 chunk: `text-be6c4233-0007`
- 图片: uri=`assets/images/image-be6c4233-0008.png`，图题=``，OCR=True
- 前文: 低频滚降。可提供 115 赫兹下每倍频程 6 dB 的低频滚降。可以用它来补偿近讲效应，或减少使乐器声变得低沉或浑浊的低频。

![image-be6c4233-0008](assets/images/image-be6c4233-0008.png)

**content**（102 tokens）：

```text
[图: image-be6c4233-0008]
图内文字：+5
dB
-10
2
1000
20
50
100
Hz
Flat Response
Low Frequency Cutoff
Low Frequency Rolloff
前文：低频滚降。可提供 115 赫兹下每倍频程 6 dB 的低频滚降。可以用它来补偿近讲效应，或减少使乐器声变得低沉或浑浊的低频。
```

---

## #009 · text · PDF p.5 · 115 tokens

- chunk_id: `text-be6c4233-0009`
- 标题路径: `设置衰减`
- 字段: contains_code=false，code_languages=[]

**content**（115 tokens）：

```text
设置衰减

衰减开关可以在不改变频率响应情况下降低信号电平。这样可以防止音量极高的声音导致话筒发生过载失真。

0 dB 适用于“安静”到“正常”音量级别。

−15 dB 适用于鼓、号角或吉他音箱等音量极高的音源。

−25 dB 适用于从近讲效应（小于 10 厘米）到鼓、号角或吉他音箱等音量极高的音源。
```

---

## #010 · text · PDF p.5 · 86 tokens

- chunk_id: `text-be6c4233-0010`
- 标题路径: `负载阻抗`
- 字段: contains_code=false，code_languages=[]

**content**（86 tokens）：

```text
负载阻抗

高输入声压级能力，输出限幅电平，以及随话筒前置放大器输入负载阻抗而变化的动态范围。舒尔推荐的最小输入负载阻抗为 1000 欧姆。大多数现代话筒前置放大器均符合此要求。更高的阻抗具有可满足这些技术参数的更好性能。
```

---

## #011 · text · PDF p.5–6 · 187 tokens

- chunk_id: `text-be6c4233-0011`
- 标题路径: `立体声配对话筒夹`
- 关联 chunk: `image-be6c4233-0012`, `image-be6c4233-0013`
- 字段: contains_code=false，code_languages=[]

**content**（187 tokens）：

```text
立体声配对话筒夹

立体声话筒可以拾取布置在立体空间结构中的音源，适用于播音、录音或扩声应用。舒尔 A27M 可以将两支话筒固定在同一个话筒夹上，话筒之间的分离角度和垂直距离可以灵活调整，以实现在狭小的空间内灵活布置立体声话筒。

安装
[图: image-be6c4233-0012]

1. 如图所示，调节垂直间隔。
2. 安装在话筒夹上，并使用 5/8 英寸-27 螺纹话筒夹。
3. 使用滚花把手调节话筒角度。使用把手顶部的 45 度参考标记，设置所需角度。
[图: image-be6c4233-0013]
```

---

## #012 · image · PDF p.6 · 39 tokens

- chunk_id: `image-be6c4233-0012`
- 标题路径: `立体声配对话筒夹 > 安装`
- 关联 chunk: `text-be6c4233-0011`
- 图片: uri=`assets/images/image-be6c4233-0012.png`，图题=``，OCR=False
- 后文: 1. 如图所示，调节垂直间隔。

![image-be6c4233-0012](assets/images/image-be6c4233-0012.png)

**content**（39 tokens）：

```text
[图: image-be6c4233-0012]
后文：1. 如图所示，调节垂直间隔。
```

---

## #013 · image · PDF p.6 · 65 tokens

- chunk_id: `image-be6c4233-0013`
- 标题路径: `立体声配对话筒夹 > 安装`
- 关联 chunk: `text-be6c4233-0011`
- 图片: uri=`assets/images/image-be6c4233-0013.png`，图题=``，OCR=True
- 前文: 3. 使用滚花把手调节话筒角度。使用把手顶部的 45 度参考标记，设置所需角度。

![image-be6c4233-0013](assets/images/image-be6c4233-0013.png)

**content**（65 tokens）：

```text
[图: image-be6c4233-0013]
图内文字：A27M
前文：3. 使用滚花把手调节话筒角度。使用把手顶部的 45 度参考标记，设置所需角度。
```

---

## #014 · text · PDF p.6 · 106 tokens

- chunk_id: `text-be6c4233-0014`
- 标题路径: `立体声录音技术`
- 关联 chunk: `image-be6c4233-0015`
- 字段: contains_code=false，code_languages=[]

**content**（106 tokens）：

```text
立体声录音技术

下表显示了最常用的立体声技术。您应注意，话筒的使用技巧与个人的品味和喜好相关，没有一个绝对“正确”的话筒放置位置。有关详细信息，可在 www.shure.com (www.shure.com/stereo-tech) 搜索“Stereo Techniques（立体声技巧）”。
[图: image-be6c4233-0015]
```

---

## #015 · image · PDF p.6 · 116 tokens

- chunk_id: `image-be6c4233-0015`
- 标题路径: `立体声录音技术`
- 关联 chunk: `text-be6c4233-0014`
- 图片: uri=`assets/images/image-be6c4233-0015.png`，图题=``，OCR=True
- 前文: 下表显示了最常用的立体声技术。您应注意，话筒的使用技巧与个人的品味和喜好相关，没有一个绝对“正确”的话筒放置位置。有关详细信息，可在 www.shure.com (www.shure.com/stereo-tech) 搜索“Stereo Techniques（立体声技巧）”。

![image-be6c4233-0015](assets/images/image-be6c4233-0015.png)

**content**（116 tokens）：

```text
[图: image-be6c4233-0015]
图内文字：110°
90°
30 cm
17cm
A27M
前文：下表显示了最常用的立体声技术。您应注意，话筒的使用技巧与个人的品味和喜好相关，没有一个绝对“正确”的话筒放置位置。有关详细信息，可在 www.shure.com (www.shure.com/stereo-tech) 搜索“Stereo Techniques（立体声技巧）”。
```

---

## #016 · text · PDF p.7–9 · 503 tokens

- chunk_id: `text-be6c4233-0016`
- 标题路径: `规格`
- 关联 chunk: `table-be6c4233-0017`, `table-be6c4233-0018`, `table-be6c4233-0019`, `image-be6c4233-0020`, `image-be6c4233-0021`, `image-be6c4233-0022`
- 字段: contains_code=false，code_languages=[]

**content**（503 tokens）：

```text
话筒头类型

驻极体电容器

指向性形状

心形指向性

频率响应

20 到 20,000 赫兹

输出阻抗

150 Ω

灵敏度

开路电压, @ 1 千赫, 典型

–37 分贝伏/帕[1] (14.1 毫伏)

最大声压级

1% THD 下 1 千赫[2]
[表: table-be6c4233-0017]

信噪比[3]

80 dB

动态范围

@ 1 千赫
[表: table-be6c4233-0018]

削波电平

20 赫兹 到 20 千赫茲, 1% THD
[表: table-be6c4233-0019]

自噪声

等同声压级, A-加权, 典型

14 分贝声压级

共模抑制

10 到 100,000 千赫茲

≥50 dB

衰减开关

0 , -15 , -25 dB

低频滤波开关

平直的，低于 115 赫兹时 –6 分贝/倍频，或低于 80 赫兹时–18 分贝/倍频

接头插头

三针脚专业音频 (XLR)，插头，平衡式

极性

震膜上的正压力能够在针脚 2 上产生相对针脚 3 的正电压

电源要求

11–52 V DC[4] 幻像电源 (IEC-61938)

4.7 mA, 最大值

净重

100 克 (3.5 盎司)

[1] 1 Pa=94 dB SPL

[2]在指定的声压级下，输入信号等于话筒头输出时话筒前置放大器的总谐波失真。

[3]信噪比是 94 dB 声压级和自身噪声A权重同等声压级之间的差额

[4]所有产品规格测量均为使用 48 伏直流幻像电源得出。话筒可在更低的电压下工作，但是动态余量和灵敏度会略微降低。
[图: image-be6c4233-0020]
[图: image-be6c4233-0021]
[图: image-be6c4233-0022]
```

---

## #017 · table · PDF p.7 · 227 tokens

- chunk_id: `table-be6c4233-0017`
- 标题路径: `规格 > 最大声压级`
- 关联 chunk: `text-be6c4233-0016`
- 表格: 表题=`最大声压级`，行数=6，列=['状态', '负载', '最大声压级']
- 原表 HTML 已存于 JSON；截图: `assets/tables/table-be6c4233-0017.png`

![table-be6c4233-0017](assets/tables/table-be6c4233-0017.png)

**content**（227 tokens）：

```text
[表: table-be6c4233-0017]
表题：最大声压级
说明：1% THD 下 1 千赫[2]
行数据：
- 状态：衰减开启 | 负载：5000 欧姆负载 | 最大声压级：170 dB
- 状态：衰减开启 | 负载：2500 欧姆负载 | 最大声压级：164 dB
- 状态：衰减开启 | 负载：1000 欧姆负载 | 最大声压级：159 dB
- 状态：衰减关闭 | 负载：5000 欧姆负载 | 最大声压级：145 dB
- 状态：衰减关闭 | 负载：2500 欧姆负载 | 最大声压级：139 dB
- 状态：衰减关闭 | 负载：1000 欧姆负载 | 最大声压级：134 dB
```

---

## #018 · table · PDF p.7 · 98 tokens

- chunk_id: `table-be6c4233-0018`
- 标题路径: `规格 > 动态范围`
- 关联 chunk: `text-be6c4233-0016`
- 表格: 表题=`动态范围`，行数=3，列=['负载', '动态范围']
- 原表 HTML 已存于 JSON；截图: `assets/tables/table-be6c4233-0018.png`

![table-be6c4233-0018](assets/tables/table-be6c4233-0018.png)

**content**（98 tokens）：

```text
[表: table-be6c4233-0018]
表题：动态范围
说明：@ 1 千赫
行数据：
- 负载：5000 欧姆负载 | 动态范围：131 dB
- 负载：2500 欧姆负载 | 动态范围：125 dB
- 负载：1000 欧姆负载 | 动态范围：120 dB
```

---

## #019 · table · PDF p.7 · 116 tokens

- chunk_id: `table-be6c4233-0019`
- 标题路径: `规格 > 削波电平`
- 关联 chunk: `text-be6c4233-0016`
- 表格: 表题=`削波电平`，行数=3，列=['负载', '削波电平']
- 原表 HTML 已存于 JSON；截图: `assets/tables/table-be6c4233-0019.png`

![table-be6c4233-0019](assets/tables/table-be6c4233-0019.png)

**content**（116 tokens）：

```text
[表: table-be6c4233-0019]
表题：削波电平
说明：20 赫兹 到 20 千赫茲, 1% THD
行数据：
- 负载：5000 欧姆负载 | 削波电平：15 dBV
- 负载：2500 欧姆负载 | 削波电平：9 dBV
- 负载：1000 欧姆负载 | 削波电平：3 dBV
```

---

## #020 · image · PDF p.8 · 104 tokens

- chunk_id: `image-be6c4233-0020`
- 标题路径: `规格`
- 关联 chunk: `text-be6c4233-0016`
- 图片: uri=`assets/images/image-be6c4233-0020.png`，图题=`典型频率响应`，OCR=True
- 前文: [4]所有产品规格测量均为使用 48 伏直流幻像电源得出。话筒可在更低的电压下工作，但是动态余量和灵敏度会略微降低。

![image-be6c4233-0020](assets/images/image-be6c4233-0020.png)

**content**（104 tokens）：

```text
[图: image-be6c4233-0020]
图题：典型频率响应
图内文字：+20
+10
15 cm
dB
-10
-20
20
100
200
10k
20k
50
500
2k
5k
1k
- Hz
前文：[4]所有产品规格测量均为使用 48 伏直流幻像电源得出。话筒可在更低的电压下工作，但是动态余量和灵敏度会略微降低。
```

---

## #021 · image · PDF p.9 · 117 tokens

- chunk_id: `image-be6c4233-0021`
- 标题路径: `规格`
- 关联 chunk: `text-be6c4233-0016`
- 图片: uri=`assets/images/image-be6c4233-0021.png`，图题=`典型指向性图案`，OCR=True
- 前文: [4]所有产品规格测量均为使用 48 伏直流幻像电源得出。话筒可在更低的电压下工作，但是动态余量和灵敏度会略微降低。

![image-be6c4233-0021](assets/images/image-be6c4233-0021.png)

**content**（117 tokens）：

```text
[图: image-be6c4233-0021]
图题：典型指向性图案
图内文字：1800
1500
1200
900
900 900
900
=20 dB
-15 dB
-10 dB
600
-5dB
300
00
2500 Hz
250 Hz
6400 Hz -
1000 Hz•
10000 Hz
前文：[4]所有产品规格测量均为使用 48 伏直流幻像电源得出。话筒可在更低的电压下工作，但是动态余量和灵敏度会略微降低。
```

---

## #022 · image · PDF p.9 · 78 tokens

- chunk_id: `image-be6c4233-0022`
- 标题路径: `规格`
- 关联 chunk: `text-be6c4233-0016`
- 图片: uri=`assets/images/image-be6c4233-0022.png`，图题=`整体尺寸`，OCR=True
- 前文: [4]所有产品规格测量均为使用 48 伏直流幻像电源得出。话筒可在更低的电压下工作，但是动态余量和灵敏度会略微降低。

![image-be6c4233-0022](assets/images/image-be6c4233-0022.png)

**content**（78 tokens）：

```text
[图: image-be6c4233-0022]
图题：整体尺寸
图内文字：20mm
AAA
122 mm
前文：[4]所有产品规格测量均为使用 48 伏直流幻像电源得出。话筒可在更低的电压下工作，但是动态余量和灵敏度会略微降低。
```

---

## #023 · text · PDF p.9 · 52 tokens

- chunk_id: `text-be6c4233-0023`
- 标题路径: `附件`
- 关联 chunk: `table-be6c4233-0024`, `table-be6c4233-0025`
- 字段: contains_code=false，code_languages=[]

**content**（52 tokens）：

```text
提供的附件
[表: table-be6c4233-0024]

可选配附件
[表: table-be6c4233-0025]

注意：仅限于 KSM137/SL 立体声。
```

---

## #024 · table · PDF p.9 · 134 tokens

- chunk_id: `table-be6c4233-0024`
- 标题路径: `附件 > 提供的附件`
- 关联 chunk: `text-be6c4233-0023`
- 表格: 表题=`提供的附件`，行数=4，列=['附件', '型号']
- 原表 HTML 已存于 JSON；截图: `assets/tables/table-be6c4233-0024.png`

![table-be6c4233-0024](assets/tables/table-be6c4233-0024.png)

**content**（134 tokens）：

```text
[表: table-be6c4233-0024]
表题：提供的附件
行数据：
- 附件：便携盒可装入两个 KSM137 或 KSM141 话筒和 A27M 立体声棒 | 型号：A100C
- 附件：适用于 KSM141 和 KSM137 的泡沫防风罩 | 型号：A100WS
- 附件：话筒夹 | 型号：A57F
- 附件：立体声话筒转接器 | 型号：A27M
```

---

## #025 · table · PDF p.9 · 91 tokens

- chunk_id: `table-be6c4233-0025`
- 标题路径: `附件 > 可选配附件`
- 关联 chunk: `text-be6c4233-0023`
- 表格: 表题=`可选配附件`，行数=2，列=['附件', '型号']
- 原表 HTML 已存于 JSON；截图: `assets/tables/table-be6c4233-0025.png`

![table-be6c4233-0025](assets/tables/table-be6c4233-0025.png)

**content**（91 tokens）：

```text
[表: table-be6c4233-0025]
表题：可选配附件
行数据：
- 附件：隔振装置 | 型号：A53M
- 附件：Popper Stopper 防噗声滤网® | 型号：PS-6
后文：注意：仅限于 KSM137/SL 立体声。
```

---

## #026 · text · PDF p.10 · 243 tokens

- chunk_id: `text-be6c4233-0026`
- 标题路径: `认证`
- 字段: contains_code=false，code_languages=[]

**content**（243 tokens）：

```text
认证

本产品符合所有相关欧盟指令的基本要求，并且允许使用 CE 标志。

可从以下地址获得“CE 符合性声明”：www.shure.com/europe/compliance

授权的欧洲代表：
Shure Europe GmbH
欧洲、中东、非洲总部
部门：欧洲、中东、非洲审批部
Jakob-Dieffenbacher-Str.12
75031 Eppingen, Germany
电话：+49-7262-92 49 0
传真：+49-7262-92 49 11 4
电子邮件：info@shure.de

Trademark Notices: The circular S logo, the stylized Shure logo, the word “Shure,” and “ShureLock” are registered trademarks of Shure Incorporated in the United States. “Popper Stopper” is a trademark of Shure Incorporated in the United States. “Mylar” is a registered trademark of E.I. DuPont de Nemours and Company in the United States. These marks may be registered in other jurisdictions.

Patent Notice: Patent Des. 479, 837
```

---
