# 更新日志

## 1.0.1

- 持久化数据改存到 data/plugin_data/astrbot_plugin_chat_context/（成员昵称记忆 members.json），不再写入 data/plugins 或插件自身目录，符合插件市场持久化路径规范。
- 临时内容块标记同时兼容 mark_as_temp 与 make_as_temp 两个名称，确保唤醒注入不进入会话历史、不影响提示词缓存。

## 1.0.0

- 首个开源版本，提供群聊上下文缓存、唤醒上下文注入、引用编号、主动接话、辱骂守卫与成员昵称记忆。
