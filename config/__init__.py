"""
配置管理模块

向后兼容的导入层。所有实际配置均定义在 config/settings.py。
"""

from config.settings import Config, config

__all__ = ["Config", "config"]
