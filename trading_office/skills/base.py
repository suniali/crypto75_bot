from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Type


@dataclass
class SkillResult:
    success: bool
    summary: str
    data: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


class BaseSkill:
    name: str = ""
    title: str = ""
    category: str = "general"  # crypto, forex, news, social, risk, journal
    description: str = ""
    requires_approval: bool = False

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """اعتبارسنجی یا اعمال مقادیر پیش‌فرض پارامترها."""
        return params

    def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> SkillResult:
        raise NotImplementedError("هر مهارت باید متد execute را پیاده‌سازی کند.")

    def run(self, context: Dict[str, Any], params: Optional[Dict[str, Any]] = None) -> SkillResult:
        clean_params = self.validate_params(params or {})
        return self.execute(context=context, params=clean_params)


class SkillRegistry:
    """ثبت و بازیابی مهارت‌های استاندارد."""

    def __init__(self) -> None:
        self._skills: Dict[str, BaseSkill] = {}

    def register(self, skill_cls: Type[BaseSkill]) -> Type[BaseSkill]:
        instance = skill_cls()
        if not instance.name:
            raise ValueError(f"مهارت {skill_cls.__name__} باید مقدار name داشته باشد.")
        self._skills[instance.name] = instance
        return skill_cls

    def get(self, name: str) -> BaseSkill:
        if name not in self._skills:
            raise KeyError(f"مهارت '{name}' در رجیستری ثبت نشده است.")
        return self._skills[name]

    def list_skills(self, category: Optional[str] = None) -> List[BaseSkill]:
        skills = list(self._skills.values())
        if category:
            skills = [s for s in skills if s.category == category]
        return skills


skill_registry = SkillRegistry()


def register_skill(cls: Type[BaseSkill]) -> Type[BaseSkill]:
    """دکوراتور برای ثبت خودکار مهارت‌ها."""
    return skill_registry.register(cls)