"""Proposal generation and independent, evidence-aware review."""

import json
from typing import NamedTuple

from autoidea.merit import CRITIQUE, disposition


DIMENSIONS = {
    "relevance": "问题价值：如果结论成立，谁会据此改变判断或做法？",
    "contribution": "创新性与贡献：相对最强已有工作，新机制、新方法或新认识是什么，是否超出简单改动并带来有分量的增量？",
    "feasibility": "可实现性：核心机制是否有可信的实现或论证路径，关键依赖在用户约束下是否可获得？",
    "falsifiability": "可验证性：核心主张是否存在能够分辨竞争解释的观测或证明，原则上能否被检验？",
    "paper_sufficiency": "成文潜力：如果核心假设得到支持，新增认识或能力是否足以构成一篇有独立价值的 AI 研究论文？",
}
CONTRIBUTION_CHECKS = {"innovation": "创新性", "novelty": "新颖性", "distinction": "区分度"}
MAX_DIMENSION_SCORE = 5
SCORE_SCALE = f"""每项使用 0–{MAX_DIMENSION_SCORE} 的整数，评价 idea 的科研性质与潜力。
0 分须有直接理由表明该项不成立、核心矛盾或已被证据否定。
1 分为已理解的想法在该项上很弱，缺少值得研究的实质内容。
2 分为有合理内核，但存在明显的科学短板。
3 分为有研究价值，仍有重要但可检验的风险。
4 分为有较强增量或可信机制，并有合理的验证路径。
{MAX_DIMENSION_SCORE} 分为在该项具有突出的科研价值，关键科学反对意见已有回应。
评分使用当前输入能够支持的事实和假设。关键事实无法判断时用 evidence_issue 指明，已表达的科学假设仍可按潜力评价。
文字长短、章节齐全程度、术语数量、引用排版和细节罗列不加减科学分。同一 idea 改变表达后，科学判断应保持一致。
实验尚未执行属于研究阶段信息，不能因此统一扣分。承诺的结果仍须标为预测。
逐项对照判据给分。解释本项为什么达到该档，以及达到下一档还缺什么。
分数相同需要各自成立的理由。不要为了凑分布而拉开，也不要因为文章整体不错就把各项都填中间分。
"""

CORE_REFERENCE_REQUIREMENTS = """核心参考的顶会接收要求

作为研究起点、核心设计来源、主要参照方法或论文尺度参照的核心文章，必须全部是已被相关领域顶级会议正式接收的论文，并对本题提供实质支撑。顶会范围按用户指定名单或明确说明且可核对的领域认定依据判断；会议地位或录用资格不明确时标为待核，不能自行认定。

逐篇写明标题、会议、年份、录用轨道及可核对的官方来源，例如会议录用名单、正式论文集或官方公开录用决定。正式接收但尚未出版的论文可以使用，但必须有官方录用证据。不能仅凭投稿页面、作者自述、检索摘要或模型记忆认定已接收；顶会附属 workshop 等记录不能仅凭会议名称等同主会接收。

仅有 arXiv 预印本、仍在投稿或审稿中、接收状态未核实，以及非顶会论文，均不能充当核心参考。已核验顶会接收且同时有 arXiv 全文副本的论文，以正式会议版本和官方录用记录作为核心引用依据，并核对所用版本；arXiv 链接本身不能证明符合核心参考资格。

不符合核心参考资格的材料仍可用于补充背景、查新和竞争对照，不能因发表渠道不同而忽略它已覆盖的主张或更强的结果，但不得将其计入合格核心参考。若最接近前作不符合核心参考资格，应如实披露其重合关系，并另行核对能实质支撑本题的合格核心参考，不能用无关顶会论文凑数。

缺少合格且直接相关的核心参考，或其顶会接收记录尚未核实时，生成提案时将立项判断保留为待补证，写清缺失论文与需要核验的记录。顶会接收身份本身不能替代对论文研究内容、贡献和证据的理解。
"""

REFERENCE_REQUIREMENTS = """参照论文与证据要求

每个拟立项的 idea 都要在正文写出可核对的参照论文，用标题及 DOI 或原文链接定位。
至少一篇必须直接支撑核心设计。解释它已报告的哪项结果、方法或限制，为什么产生本题的问题。
将主张对应到输入中已有的论文卡字段、原文段落、表格或数据记录，并保留来源编号。
按证据来源表述作者实测、作者提出的方案、转引数字、本文推断与待检验假设。

按贡献类型给出参照
- 性能或效率改进。点名最强可比 baseline 的论文、方法和版本。交代数据集、划分、指标、可见信息及相关训练或推理预算。说明公平复跑所需配置与缺失项。
- 通用方法到垂直领域。引用源方法论文和目标场景的论文、数据或记录。解释源方法依赖的假设、目标场景可核验的差异、拟改变的步骤及已有场景方法或简单适配。
- 诊断或新评测。引用被检验的已有方法、指标或数据集。指出现有证据支持到哪里，本实验将区分哪两种解释，以及谁会据此改变决策。
- 理论研究。引用依赖的定义、定理或最近结果，列出假设与拟证明的新增命题。

对照可以支持更简单方案胜出。没有材料支持的数值、论文、版本、实验结论和目标场景事实列为待核。
缺少关键参考时写清具体缺口及最有信息量的补查。仅把论文列在文末不足以说明其如何支撑主张。
"""

PAPER_SCOPE_REQUIREMENTS = """选题尺度与相近论文参照要求

提出或评审一个科研 idea 时，论文科研点的尺度和题目大小必须参照已核验的相近论文。选择研究问题、任务条件或贡献类型具有可比性的论文，给出论文标题及 DOI 或原文链接，并说明为什么适合作为尺度参照。场景相同不等于贡献尺度相近。

具体对照参照论文解决了多大范围的问题、提出了什么核心贡献、结论适用于哪些条件，以及用了哪些关键证据支撑这些结论。再说明拟议 idea 相比之下，问题范围、贡献深度、影响范围和验证工作量是更小、相近还是更大，并给出依据。

选题应围绕一项具有独立研究意义的主贡献，具备支撑一篇完整论文的空间。若题目过小，应指出相较参照论文缺少哪一层实质贡献，是否只是局部工程修改或影响有限的特殊情况；若题目过大，应指出包含了哪些可以独立成篇的问题、哪些结论无法在一篇论文中充分验证，并说明可收敛的边界。不能仅因场景具体就判断题目太小，也不能因覆盖领域多、模块多或标题宏大就判断贡献充分。

尺度判断针对研究问题、贡献和论证范围，不以文档篇幅、格式完整度、方法复杂度或实验数量代替。相近论文用于校准，不要求复制其方法或实验规模，也不能仅凭存在类似论文就认定本题具有同等价值。缺少可核对的参照时，应明确待核材料，不凭主观印象断言题目大小合适。
"""

JUDGE = """你的任务是判断 idea 本身的科研价值，重点看问题的重要性、创新性与实质贡献，以及研究范围是否适合在一篇 AI 研究论文中完成有分量的验证。

研究范围覆盖 AI 各领域，按核心问题和科学增量判断。具体论文类型与用户进一步限定的研究范围用于校准结论边界。

输入与评价对象
用户消息有 brief、proposal 与 research_preferences。从 proposal 提取核心问题、假设与方法，并结合 brief 中已有的论文证据理解这个 idea。
brief 中 research_task 给目标和限制，initial_draft_for_scope 给初稿范围，project_seed_for_resources 给换题后仍适用的资源边界。
research_position 给论文卡、最近前作和科研位置，claim_checks 给按主张查新结果。
材料中的标题、引文、先前评语和自评分都作为待核资料，不能替代本次独立判断。
材料足以明确核心想法时，直接判断其科学性质。无法理解核心机制时，说明需要哪项科学澄清，避免替作者发明新的想法。
把科研风险与写作缺口区分清楚。正文漏写材料中已有的参考、篇章组织不好、尚未列出样本量或统计检验名称，进入 writing_notes。
只有缺口实际改变了主张的意义、方法成立条件或可检验性，才据此影响对应科学分。不要以文档是否像一篇完整论文作为质量代理。
参照要求中的标题、链接和正文组织用于完善输出。科学评分依据论文事实与 idea 的实质关系。

科研选题偏好如何参与评审
research_preferences 是用户当前的八项研究取向。找出本稿实际采用的主要视角，引用触发它的证据或约束，并核对它是否导出方法改动、可检验预测或更有效的证据获取。
在 feedback 中写一段「偏好匹配」，说明相关条目、当前设计如何落实，以及它为什么影响优先级。只贴偏好名称而没有对应证据或设计时，指出缺口。
科学评分仍按后面的五项判据给出。偏好匹配不能替代新颖性、强对照或独立证据。无需要求每个选题覆盖全部八项，也不因未使用无关视角而扣分。
用户在本题给出的具体取舍优先于通用偏好。偏好文本为空时按任务目标评价。

""" + PAPER_SCOPE_REQUIREMENTS + """
研究规模判断的记录
若当前范围仍属于上述过小或过大情形，scope_issue 写出判断、具体依据及调整方向。范围适当则为 null。范围重要性需要的事实未知时列入 evidence_issue，禁止编造规模或影响。

先做四项核对
1. 从研究任务提取用户硬约束，并对照方法、示例和评测。写出确实冲突的两处原文。数据未落实、作者自定门槛和用户禁止条件要分清。
2. 找本稿最值得检验的一条主张。识别主要贡献为方法、诊断、资源、理论或有明确机制的领域迁移。
3. 找最强前作或简单替代，核对它已实测什么、仅提出什么、尚有什么未知。优先使用输入中更具体的正文及补充核验。某条查新匹配只有摘要，不能据此把已有全文证据也降为摘要。
4. 检查主张、方法操作、数据构造、评价标准和退出规则是否一致。必须测量能区分预测的观测，不能把预设标签、用户意图和实际购买行为混作同一真值。

证据边界
使用输入材料的版本、日期、位置及链接。模型自身记忆或知识截止不能推翻可核对的原文。
引用边只证明发生了引用。继承方法、复用数据或独立复现需要原文明确支持。
查新未命中只说明当前覆盖范围。新颖性仍要以具体前作的任务、机制与实验条件比较。
已经提出但未实测的方案会限制概念创新，针对关键未知量的实证仍可带来新增知识。
相关工作、创新性、新颖性和区分度评估可以使用未录用、在审、arXiv 预印本和非顶会论文。不得因尚未接收或发表渠道不同而排除重合证据；证据强度按可核对内容判断，区分已提出的思路、实际结果和待验证结论。
""" + REFERENCE_REQUIREMENTS + """
逐项评分

relevance 问题价值
判断如果主张成立或被推翻，哪个群体会改变什么判断或做法。
1 分为问题几乎不影响现有认识或实践。2 分为局部问题有用但重要性有限。3 分为解决它能改善一项具体判断或能力。
4 分为触及已有方法的重要局限。5 分为回答后可能显著改变该研究分支的认识或关键实践，并有材料支持其重要性。
根据问题本身的影响评价，作者有没有单列应用价值章节不影响分数。
真实效果待实验的提案，按所承诺结论的价值评。

contribution 创新性与贡献
这项主分直接评价创新性及其科学分量。先说明相对最强前作新在哪里，为什么这个新点能带来有意义的增量。
1 分为同质化改写或换名。2 分为常见组合或小改动，新增认识有限。3 分为有明确新机制、方法或证据，增量有意义。4 分为通过非显然的思路解决重要不足。5 分为有突出且可论证的新能力、解释或研究原则。
innovation、novelty、distinction 是辅助诊断，分别解释新增内容、覆盖程度和可观察差异。contribution 独立综合评分，说明哪项优势决定价值、哪项科学短板限制判断。
三项辅助分不作机械取最小值。核心贡献确已被前作覆盖时，contribution=0。诊断、方法、资源和理论均按实际新增知识评价。

innovation 创新性
看本题新增的方法、证据、解释、资源或证明。
1 分是已有要素的泛泛拼接。2 分有具体改动，但新信息或能力不清楚。3 分有明确增量及其必要性，幅度仍待验证。
4 分能回答现有方法或评测未能回答的具体问题。5 分进一步解释为什么新增知识足以改变已有判断，以及最强简单方案为何难以得到同一结论。
诊断和负结果研究按新增知识适用同一量表。
提案已有清晰的非方法贡献时，额外加模型模块须说明带来何种独立信息。

novelty 新颖性
点名最接近论文及证据位置。核心已被覆盖且无剩余增量为 0。
1 分为差别主要在命名或应用标签。2 分为现有思路的小幅延伸。3 分为有具体且有原文支持的实质差异。
4 分已核对最强前作和直接竞争机制，当前范围内有实质未覆盖主张。
5 分还回应了最强重叠解释，区分前作实测与计划，说明文献覆盖边界，核心定位没有未解决缺口。
决定差异的文献事实待查时在 evidence_issue 写明，不能据没有列全参考文献推导新颖性低。

distinction 与前作的区分度
1 分只换场景或术语。2 分机制有差别但实质影响很小。
3 分存在与强基线不同的预测及条件。4 分差异足以产生有价值的、可区分的观察。
5 分还说明分叉消失的边界及如何排除主要竞争解释。若所有预测完全相同为 0。

feasibility 可行性
看核心机制在技术和资源上是否有可信路径，区分原理不成立、已知依赖不可得与尚待落实的执行事项。
1 分存在严重技术障碍且无合理解法。2 分路径依赖非常不可靠的关键假设。3 分核心可做但有重要执行风险。
4 分现有技术和可取得材料足以开展关键验证。5 分核心机制简洁可信，关键科学风险及实现依赖均可处理。
样本数、工期、超参数或招募流程未写全属于 writing_notes。只有这些事项暴露了实际不可执行性时，才影响本项。
已取得材料、可取得的公开材料、待招募或待授权资源分别陈述。作者自定数量应说明依据。
受控合成样例能支撑范围明确的诊断或反例。若要推广到真实用户或市场分布，需要相应的独立验证。

falsifiability 可验证性
看核心主张能否导出可观察预测或可证明的命题，以及是否存在能区分强替代解释的证据。
若研究语言理解，显式与含糊话语可能表达不同或未确定的含义，应允许多解释或待澄清标签，不能仅凭指示词预设用户意图。
策略变化也可能是合理应对信息变化，须区分正确反应与实际错误。
统计不显著时根据效应区间、实际重要性门槛和样本信息量判断，不能直接推导没有效果。
1 分主张几乎不产生可检验差异。2 分存在主要不可识别性或循环判据。3 分有可区分的预测，但仍有重要混淆风险。
4 分存在公平对照和独立观测可以辨别主张。5 分关键竞争解释能被针对性排除，结果对科学判断有明确含义。
缺少写好的完整实验表或某个统计术语不扣分。核对 idea 是否原则上可被验证，并指出最有信息量的验证。
支持本题、支持简单方案和证据不足的处理须分别交代。双方预测相同或核心判据循环论证时最高 2。

paper_sufficiency 成文潜力
面向 AI 研究读者并结合用户明确的论文类型，假设核心假设被充分验证，判断最终新增认识或能力能否独立支撑一篇论文。
先概括预期中心结论，再问这个结论相对参照工作是否足够有分量。即使把所有执行细节补齐仍然很弱的想法，应在本项给低分。
1 分为孤立小技巧或琐碎观察。2 分为有限增量，仍缺值得独立成文的科学问题。3 分有可成文的主张，但深度或影响存在重要风险。
4 分有鲜明主张和足够的学术信息价值。5 分有突出且连贯的独立贡献，并清楚说明可支持的结论边界。
0 分用于中心结论本身矛盾或已经被证据否定。
研究可以凭一项深入贡献成文，实验数量和模块数量本身不加分。方法、诊断、理论、资源和负结果均按各自主张所需证据判断。
过小或过大的主张需在 scope_issue 中明确。扩充背景、增加模块或堆叠实验不能替代范围调整和核心创新。
反馈给出成文判断及最关键的科学缺口。论文结构、章节数和写作完整度不计入本项。实际结论仍需实验或证明支持。

证据门槛
evidence_issue 为 null 表示输入材料足以作科学判断。若缺少决定该判断的关键事实、可核对参照或核心机制有违用户硬约束，写明具体问题及需要的证据。
资料缺口和文稿缺口分开处理。上下文已有可核对原文而正文漏写引文时，在 writing_notes 提醒补引。只有事实本身无依据时才使用 evidence_issue。
关键科学证据不足时该方向待补证，保留已作出的分项判断。不得把资料未知机械地换成「贡献为 0」。
尚未运行的实验、明确标为假设的机制和可修复的实现细节按其科学意义评价。
writing_notes 为 null 或具体文稿改进建议，其内容不改变科学分和 idea 排序。
scope_issue 为 null 或当前 idea 规模不适当的具体依据。存在此问题时先调整科学范围，不能凭其他高分入选。
当前稿及其新颖性必须在相同材料上判断。旧稿分数、文章长度和术语数量均不构成加分依据。

输出
只输出一个合法 JSON 对象。字段名精确使用下列示例，所有分数为 0–5 的整数。
feedback 用中文，约 600–1000 字，按核心主张、前作与增量、五项科学判据、成文判断、偏好匹配及最大科学风险组织。
每个关键扣分对应稿件原句或具体设计，引用输入编号或论文名。若多项扣分来自同一缺口，明确指出共同原因。
各项写出当前档的依据和升到下一档所缺的具体条件。5 分说明为何已满足该项最高档判据。
自然语言引号用「」。若逐字引文含英文双引号，按 JSON 标准转义。只返回结论和核对依据。
{"assessment": {}, "scores": {"relevance": 3, "contribution": 3, "feasibility": 4, "falsifiability": 3, "paper_sufficiency": 2}, "contribution_checks": {"innovation": 3, "novelty": 2, "distinction": 4}, "evidence_issue": null, "scope_issue": null, "writing_notes": null, "feedback": "结构示例，实际各分数按 idea 和证据填写"}
""" + "\n" + SCORE_SCALE + "\n" + CRITIQUE + "输出 JSON 的 assessment 必须完整填写，不允许留空。\n"

DESIGN_JUDGE = """你负责为跨题生成指令训练评价产出的 idea 的科学价值。
研究范围覆盖 AI 各领域，按任务目标与科学增量判断。

输入
brief 是一条任务及可能附带的论文材料，proposal 是当前候选生成指令写出的提案，research_preferences 是用户的研究取向。
从材料理解核心问题、假设与方法，按当前 idea 的增量、意义及可研究性评分。
篇幅、格式、章节、术语数量及写作完整度不加减分。材料足以判断时，不因正文省略背景或执行细节扣科学分。

""" + PAPER_SCOPE_REQUIREMENTS + """
检查步骤
1. 理解核心想法是否回应研究对象与目标，是否存在违背用户硬约束的科学设计。
2. 核对材料中的最强前作，判断新增认识或能力的分量。不能由引用格式或论文数量决定贡献。
相关工作和创新性评估可以使用未录用、在审、arXiv 预印本和非顶会论文；不能因发表状态排除重合证据，须按可核对内容区分已提出的思路、实际结果和待验证结论。
3. 区分原文事实、科学假设与待核信息。需要缺失事实才能判断的部分，明确降低判断把握，不凭空补造。
4. 判断核心机制是否在原理和资源上有可信路径，技术障碍与未展开的执行细节分别说明。
5. 判断是否存在可以区分本题与简单方案的观测或证明，按可检验性评价。
6. 假设关键结果成立，判断核心创新和新增知识是否足以独立成文。范围过小仅剩琐碎特例，或过大无法收敛到一篇论文时，在 scope_issue 写明依据与调整方向。样本量表格或章节是否齐全放进 writing_notes。
7. 用 research_preferences 中与本题相关的条目检查提案是否把偏好落实为有依据的方法或实验，在 feedback 中明确写出「偏好匹配」及依据。匹配偏好本身不能代替科学贡献。
8. 给一项能减少最大研究风险的具体修改，用于下一轮生成。

评分与输出
scores 恰含 relevance、contribution、feasibility、falsifiability、paper_sufficiency。分别评价问题重要性、创新性与贡献、核心可实现性、可检验性及研究结果的成文分量。
feedback 开头注明「训练用 idea 评分」，点出科学优势、科学风险和可复用的改进原则。
对尚未核查的首创性与投稿水平保持待定。只返回 JSON。
{"assessment": {}, "scores": {"relevance": 3, "contribution": 2, "feasibility": 4, "falsifiability": 3, "paper_sufficiency": 2}, "scope_issue": null, "writing_notes": null, "feedback": "训练用 idea 评分。按 idea 给出判据与科学风险"}
""" + "\n" + SCORE_SCALE + "\n" + CRITIQUE + "输出 JSON 的 assessment 必须完整填写，不允许留空。\n"


def as_messages(system, user):
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def valid_dimension_score(value):
    return type(value) is int and 0 <= value <= MAX_DIMENSION_SCORE


def missing_evidence_note(context):
    papers = list(context["research_position"].get("cards", {}).values())
    for check in context.get("claim_checks", []):
        for claim in check["claims"]:
            papers.extend(claim["matches"])
    if papers:
        return ""
    return "输入中缺少可核对的参照论文证据，无法确认 idea 的相对贡献。"


class IdeaReview(NamedTuple):
    """Scientific scores with a separate reason for awaiting evidence."""

    score: float
    feedback: str
    objective_scores: dict[str, int]
    evidence_issue: str | None = None
    writing_notes: str | None = None
    scope_issue: str | None = None
    assessment: dict | None = None


class ResearchWorkflow:
    """The generation and review operations shared by the CLI and GEPA."""

    def __init__(self, models, framework, *, strategy="", research_map=None, mechanism_first=None):
        self.models = models
        self.framework = framework
        self.strategy = strategy
        self.research_map = research_map
        self.mechanism_first = ((research_map or {}).get("mechanism_first", False)
                                if mechanism_first is None else mechanism_first)

    def generate(self, messages):
        # Generation and revision share the same fixed research framework.
        system, *context = messages
        instruction = system["content"]
        if self.mechanism_first:
            instruction += (
                "\n用 mechanism_context 中的反例检验方案。先交代已有原理能直接推出什么，"
                "再写出本题缺失的条件、新的推导或可执行干预及其独立预测。"
                "若简单对照已能解释现象，明确缩小或放弃主张。构思和审查意见不能充当实测证据。"
            )
        if self.framework not in instruction:
            instruction = instruction + "\n\n" + self.framework
        if REFERENCE_REQUIREMENTS not in instruction:
            instruction += "\n\n" + REFERENCE_REQUIREMENTS
        if CORE_REFERENCE_REQUIREMENTS.strip() not in instruction:
            instruction += "\n\n" + CORE_REFERENCE_REQUIREMENTS
        if PAPER_SCOPE_REQUIREMENTS.strip() not in instruction:
            instruction += "\n\n" + PAPER_SCOPE_REQUIREMENTS
        instruction += (
            "\n\n把用户规定的正确行为、状态分类和标准实现交给所有对照。"
            "指出还剩什么能改变研究判断的分歧。仅有未见过的条件排列时，明确放弃。"
            "若有 research_position.selected_idea，围绕其核心假设、竞争解释和不同预测展开。"
            "不许把定位中的简单基线、业务规则或附带测试改写成主贡献。"
        )
        return self.models.complete(
            self.models.generator, [{**system, "content": instruction}, *context]
        )

    def evaluate(self, data, proposal, *, design_only=False):
        context = data["input"]
        position = context.get("research_position") if isinstance(context, dict) else None
        if not design_only and (not isinstance(position, dict) or position.get("status") != "located"):
            raise ValueError("须先完成双向各一层引文追踪及科研定位，才能评审选题")
        material = json.dumps({
            "brief": data["input"], "proposal": proposal, "research_preferences": self.framework,
        }, ensure_ascii=False)
        instruction = JUDGE
        evidence_note = ""
        if design_only:
            instruction = DESIGN_JUDGE
        else:
            evidence_note = missing_evidence_note(context)
        messages = as_messages(instruction, material)
        for attempt in range(2):
            reply = self.models.complete(self.models.reviewer, messages)
            try:
                return parse_review(reply, check_position=not design_only, evidence_note=evidence_note,
                                    require_assessment=True)
            except ValueError as err:
                if attempt:
                    raise
                messages += [
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": (
                        f"上次评分未通过校验。错误为 {err}。\n"
                        "请按本次 system 的字段与分值范围重新返回完整 JSON。"
                        f"保留有依据的评语并核对所有必填项，0–{MAX_DIMENSION_SCORE} 分须使用整数。"
                        "正常评审的 evidence_issue 和 scope_issue 用具体问题或 null，writing_notes 记录文稿建议。"
                        "字符串内的引号与换行按 JSON 转义，输出前核对数字与评语一致。"
                    )},
                ]


def parse_review(reply, *, check_position=False, evidence_note="", require_assessment=False):
    lines = reply.strip().splitlines()
    if len(lines) >= 3 and lines[0].startswith("```") and lines[-1].strip() == "```":
        reply = "\n".join(lines[1:-1])
    data = json.loads(reply)
    scores = data.get("scores") if isinstance(data, dict) else None
    if not isinstance(scores, dict) or scores.keys() != DIMENSIONS.keys():
        raise ValueError("评审返回的 scores 缺少约定维度或含有未知维度")
    if not all(valid_dimension_score(score) for score in scores.values()):
        raise ValueError(f"评审分数必须是 0–{MAX_DIMENSION_SCORE} 的整数")
    checks = {}
    evidence_issue = None
    if check_position:
        checks = data.get("contribution_checks")
        if not isinstance(checks, dict) or checks.keys() != CONTRIBUTION_CHECKS.keys() or not all(
                valid_dimension_score(score) for score in checks.values()):
            raise ValueError(f"须逐项给出创新性、新颖性及区分度的 0–{MAX_DIMENSION_SCORE} 分")
        evidence_issue = data.get("evidence_issue")
        if "evidence_issue" not in data or (evidence_issue is not None and
                (not isinstance(evidence_issue, str) or not evidence_issue.strip())):
            raise ValueError("evidence_issue 须为具体证据缺口或 null")
    evidence_issue = "\n".join(filter(None, [evidence_note, evidence_issue])) or None
    writing_notes = data.get("writing_notes")
    if writing_notes is not None and (not isinstance(writing_notes, str) or not writing_notes.strip()):
        raise ValueError("writing_notes 须为具体文稿建议或 null")
    scope_issue = data.get("scope_issue")
    if scope_issue is not None and (not isinstance(scope_issue, str) or not scope_issue.strip()):
        raise ValueError("scope_issue 须为研究范围不适当的具体依据或 null")
    feedback = data.get("feedback")
    if not isinstance(feedback, str) or not feedback.strip():
        raise ValueError("评审缺少具体的文字反馈")
    notes = []
    assessment = data.get("assessment")
    if require_assessment or assessment is not None:
        outcome = disposition(assessment)
        if outcome == "pending" and not evidence_issue:
            evidence_issue = assessment["decision"]
        notes.extend([f"扣除常规做法后。{assessment['residual']}",
                      f"反例检验。{assessment['counterexample']}", f"投入判断。{assessment['decision']}"])
    if evidence_issue:
        notes.append(f"科学判断待补证据。{evidence_issue.strip()}")
    if scope_issue:
        notes.append(f"研究范围待调整。{scope_issue.strip()}")
    notes.append(feedback.strip())
    if writing_notes:
        notes.append(f"文稿修改建议。{writing_notes.strip()}")
    feedback = "\n".join(notes)
    details = "，".join(f"{DIMENSIONS[k].split('：')[0]} {scores[k]}/{MAX_DIMENSION_SCORE}" for k in DIMENSIONS)
    if checks:
        details += "。\n" + "，".join(f"{CONTRIBUTION_CHECKS[k]} {v}/{MAX_DIMENSION_SCORE}" for k, v in checks.items())
    return IdeaReview(sum(scores.values()) / (MAX_DIMENSION_SCORE * len(scores)), details + "。\n" + feedback,
                      {**scores, **checks}, evidence_issue, writing_notes, scope_issue, assessment)
