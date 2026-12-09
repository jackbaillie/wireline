// Filter controls submit their form as soon as they change; a multi-select <details> submits
// when it closes. Kept out of inline handlers so the Content-Security-Policy can forbid them.
document.addEventListener("change", (event) => {
  const control = event.target.closest("[data-autosubmit]");
  if (control?.form) control.form.submit();
});
document.addEventListener("toggle", (event) => {
  const details = event.target;
  if (details instanceof HTMLDetailsElement && details.matches("[data-autosubmit-on-close]") && !details.open) {
    details.closest("form")?.submit();
  }
}, true);
