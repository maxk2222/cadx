import { Languages } from "lucide-react";
import { useTranslation } from "react-i18next";
import { LANG_LABEL, SUPPORTED, type Lang } from "../i18n";

/** Compact language dropdown — flag-free, native-label. The select is an
 *  invisible overlay across the whole row so the row can look exactly like
 *  its footer siblings while the native dropdown still opens on click at
 *  any width (a display:none select is inert on narrow sidebars). */
export default function LanguageSwitcher({ className = "" }: { className?: string }) {
  const { i18n, t } = useTranslation();
  const cur = (SUPPORTED as readonly string[]).includes(i18n.language)
    ? (i18n.language as Lang)
    : "en";
  return (
    <label
      className={`relative mx-2 flex cursor-pointer items-center justify-center gap-2 rounded-lg px-2.5 py-1.5 text-xs text-faint transition-colors hover:bg-panel hover:text-fg md:justify-start ${className}`}
      title={t("nav:language")}
    >
      <Languages className="h-3.5 w-3.5 shrink-0" />
      <span className="hidden truncate md:inline">{LANG_LABEL[cur]}</span>
      <select
        aria-label={t("nav:language")}
        className="absolute inset-0 h-full w-full cursor-pointer appearance-none opacity-0"
        value={cur}
        onChange={(e) => void i18n.changeLanguage(e.target.value as Lang)}
      >
        {SUPPORTED.map((l) => (
          <option key={l} value={l} className="bg-panel text-fg">
            {LANG_LABEL[l]}
          </option>
        ))}
      </select>
    </label>
  );
}
