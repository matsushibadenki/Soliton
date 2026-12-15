import type { KeyboardEvent } from "react";

export function submitOnCommandReturn(
  event: KeyboardEvent<HTMLTextAreaElement>,
) {
  if (
    event.key !== "Enter" ||
    !event.metaKey ||
    event.shiftKey ||
    event.ctrlKey ||
    event.altKey ||
    event.nativeEvent.isComposing ||
    event.nativeEvent.keyCode === 229
  )
    return;

  event.preventDefault();
  if (!event.repeat) event.currentTarget.form?.requestSubmit();
}
