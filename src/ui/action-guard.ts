import { useRef, type MouseEvent } from 'react';

type Point = Pick<MouseEvent, 'clientX' | 'clientY' | 'timeStamp'>;

/** WebKit can report two taps as separate single clicks when the action changes. */
export function repeatAction(previous:Point|null, event:Point & {detail:number}, cancel:boolean) {
  if (!event.detail) return false; // Keyboard and assistive activation.
  if (event.detail > 1) return true;
  return cancel && previous !== null && event.timeStamp - previous.timeStamp < 350 &&
    Math.hypot(event.clientX - previous.clientX, event.clientY - previous.clientY) <= 16;
}

export function useActionGuard() {
  const previous = useRef<Point|null>(null);
  return (event:MouseEvent) => {
    const control = event.target instanceof Element && event.target.closest('button,a');
    if (!control) return;
    if (repeatAction(previous.current, event, control.hasAttribute('data-cancel'))) {
      event.preventDefault();
      event.stopPropagation();
      return;
    }
    const {clientX, clientY, timeStamp} = event;
    previous.current = event.detail ? {clientX, clientY, timeStamp} : null;
  };
}
