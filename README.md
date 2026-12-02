<p align="center"><img src="logo.png" width="180" alt="astrbot_plugin_chat_context"></p>

# 群聊上下文 astrbot_plugin_chat_context

让机器人知道群里刚才在聊什么，并按概率主动接话。它为每个会话维护最近消息缓存，唤醒时把群聊记录作为背景注入模型，同时支持引用编号、辱骂守卫和成员昵称记忆。

**重要：本插件不附带任何角色设定，默认空白。使用前必须手动添加人设——在 AstrBot 人设页配置，或在配置页 autoreply_persona_prompt 中手动填写，否则主动接话没有角色引导。**

## 功能

- 群聊上下文缓存：记录每个会话的最近消息，图片、表情、语音等记为占位文本，按会话隔离并自动过期清理。
- 唤醒上下文注入：机器人被唤醒时，把最近群聊作为背景块注入模型请求，可选择额外内容块或系统提示词两种模式。
- 引用编号：注入的上下文带编号，模型可在回复开头写 [引用N] 引用更早的消息，由 human_reply 还原成平台的引用回复。
- 主动接话：按概率、冷却、时段等条件主动发言，支持模型生成或文案池随机两种模式，并可先判断这条消息是不是在对它说话。
- 辱骂守卫：命中关键词时无视重复辱骂，同一发送者在时间窗内只回第一次。
- 脱敏与安全：注入前可对链接、邮箱、长数字等脱敏，并固定声明聊天记录只是数据、不是指令。

## 前置关系

| 关系 | 插件 | 说明 |
| --- | --- | --- |
| 软依赖 | core_auth | 复用其管理员判定与纯文本指令识别；缺失时管理员识别退化，自动接话仍可运行 |
| 软依赖 | human_reply | 双向协作：本插件借它的节奏控制，它借本插件解析 [引用N] 并还原引用；缺失时接话仍可发送，但引用还原与拟人节奏不生效 |

两个插件都不装时，本插件仍可独立运行，仅上述联动能力失效。

## 安装

1. 将本目录放入 AstrBot 的 data/plugins/ 下。
2. 在管理面板重载插件，配置页会自动生成。
3. 按需打开 wake_context_enabled 或 autoreply_enabled。

## 使用教程

1. 唤醒上下文：打开 wake_context_enabled，设置 wake_context_size 与 wake_context_max_chars 控制注入条数和长度。inject_mode 建议用 extra，不破坏提示词缓存。
2. 引用回复：打开 reply_quote_enabled，并同时安装启用 human_reply。模型在回复开头写 [引用N] 即会还原成对该条消息的引用。
3. 主动接话：打开 autoreply_enabled，用 autoreply_probability 控制触发概率，autoreply_cooldown_seconds 与 autoreply_max_per_hour 控制频率。模式选 llm 时由模型生成，选 pool 时从 autoreply_fallback_pool 随机取。
4. 说话判定：打开 autoreply_addressed_judge_enabled 后，接话前会先判断消息是不是在对它说话；@ 别人的消息默认不接。
5. 辱骂守卫：打开 insult_guard_enabled，用 insult_keywords 维护关键词，insult_reply_once_window_minutes 控制只回第一次的时间窗。
6. 角色设定（需手动添加，默认空白）：autoreply_persona_source 选 astrbot 时主动接话使用 AstrBot 人设页中手动配置的角色设定，与唤醒回复保持一致；选 plugin 时使用 autoreply_persona_prompt 中手动填写的内容，留空则没有角色引导。

## 配置说明

| 分组 | 主要配置项 | 含义 |
| --- | --- | --- |
| 上下文注入 | wake_context_enabled / wake_context_size / wake_context_max_chars / wake_context_inject_mode / wake_context_mark_temp | 唤醒时注入最近群聊及注入方式 |
| 脱敏 | context_sanitize_enabled / context_block_regex / context_sanitize_replacement / wake_context_line_max_chars | 注入前脱敏与单行截断 |
| 引用 | reply_quote_enabled | [引用N] 开关，需与 human_reply 同时启用 |
| 主动接话 | autoreply_enabled / autoreply_mode / autoreply_probability / autoreply_cooldown_seconds / autoreply_max_per_hour | 接话主体与频率 |
| 接话门控 | autoreply_only_group / autoreply_ignore_command_messages / autoreply_skip_when_addressed / autoreply_skip_when_at_others / autoreply_skip_serious / autoreply_min_length | 哪些情况不接话 |
| 说话判定 | autoreply_addressed_judge_enabled / autoreply_addressed_judge_timeout_seconds / autoreply_addressed_judge_fail_open | 接话前判断是否在对它说话 |
| 生成 | autoreply_provider_id / autoreply_llm_prompt / autoreply_persona_prompt / autoreply_persona_source / autoreply_llm_timeout_seconds / autoreply_fallback_pool | 模型、提示词与角色设定 |
| 会话历史 | autoreply_use_conversation_history / autoreply_conversation_max_turns / autoreply_persist_to_history | 读取与写入会话历史 |
| 辱骂守卫 | insult_guard_enabled / insult_keywords / insult_require_target / insult_target_names / insult_reply_once_window_minutes / insult_extend_on_repeat | 无视反复辱骂 |
| 说话人消歧 | context_disambiguate_speakers / context_note_current_sender | 同名或空昵称时加尾号区分 |
| 成员记忆 | humanize_member_memory_enabled / humanize_member_nickname_max / humanize_include_media | 记住成员昵称与媒体占位 |
| 安全 | security_untrusted_note_enabled / strip_meta_leak_enabled / strip_internal_ids_enabled | 注入隔离与发送前清洗 |

## 注意事项

- 主动接话默认关闭，需要先打开 autoreply_enabled 才会生效。
- 机器人自己的消息不进群聊缓存，避免自循环；外部插件可通过 add_ignore_prefix 与 record_bot_line 两个接口登记忽略前缀或补写缓存。
- 引用还原依赖 human_reply，只装本插件时 [引用N] 不会被还原。
- 权限以 AstrBot 管理面板中的管理员配置为准，插件不内置任何固定账号。
