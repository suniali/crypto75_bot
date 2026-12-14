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
        """Run a skill without allowing malformed input to crash the HTTP request."""
        safe_context = context if isinstance(context, dict) else {}
        safe_params = params if isinstance(params, dict) else {}
        try:
            clean_params = self.validate_params(safe_params)
            if not isinstance(clean_params, dict):
                raise TypeError("validate_params باید یک دیکشنری برگرداند.")
            result = self.execute(context=safe_context, params=clean_params)
            if not isinstance(result, SkillResult):
                raise TypeError("execute باید یک SkillResult برگرداند.")
            return result
        except Exception as exc:
            return SkillResult(
                success=False,
                summary=f"اجرای مهارت {self.name} با خطا متوقف شد.",
                error=f"{type(exc).__name__}: {exc}",
            )


class SkillRegistry:
    """ثبت و بازیابی مهارت‌های استاندارد."""

    def __init__(self) -> None:
        self._skills: Dict[str, BaseSkill] = {}

    def register(self, skill_cls: Type[BaseSkill]) -> Type[BaseSkill]:
        instance = skill_cls()
        if not instance.name:
            raise ValueError(f"مهارت {skill_cls.__name__} باید مقدار name داشته باشد.")
        existing = self._skills.get(instance.name)
        if existing is not None and type(existing) is not skill_cls:
            raise ValueError(
                f"نام مهارت تکراری است: '{instance.name}' قبلاً توسط {type(existing).__name__} ثبت شده است."
            )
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