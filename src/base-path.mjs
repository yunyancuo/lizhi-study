/**
 * 规范化应用基础路径（始终以 `/` 开头和结尾）。
 * @param {string} [raw] 原始路径配置
 * @returns {string} 规范化后的基础路径，如 `/` 或 `/lizhi/`
 */
export function normalizeBasePath(raw) {
  const value = String(raw || '').trim();
  if (!value || value === '/') return '/';
  return `/${value.replace(/^\/+|\/+$/g, '')}/`;
}

/**
 * 为站内绝对路径拼接基础路径前缀（支持根路径 `/` 与子路径如 `/lizhi/`）。
 * 外部链接、data URI 与 blob URI 保持原样。
 * @param {string} target 目标路径
 * @param {string} [base='/'] 基础路径
 * @returns {string} 拼接后的路径
 */
export function withBase(target, base = '/') {
  const raw = String(target || '');
  if (!raw || /^(?:[a-z][a-z0-9+.-]*:|\/\/)/i.test(raw)) return raw;
  const normalizedBase = normalizeBasePath(base);
  const cleanTarget = raw.replace(/^\/+/, '');
  return `${normalizedBase}${cleanTarget}`;
}

/**
 * 在子路径部署模式下，改写题目 HTML 中的站内图片绝对路径。
 * @param {string} html 原始 HTML 字符串
 * @param {string} [base='/'] 基础路径
 * @returns {string} 处理后的 HTML
 */
export function rewriteAssetUrls(html, base = '/') {
  const normalizedBase = normalizeBasePath(base);
  const source = html || '';
  if (normalizedBase === '/') return source;
  return source.replace(/(src=["'])\/assets\/images\//g, `$1${normalizedBase}assets/images/`);
}
