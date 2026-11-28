import { useEffect, useRef } from "react";
import Lenis from "lenis";

/**
 * Applies Lenis smooth (momentum) scrolling to a specific scrollable
 * container, rather than the whole page — this app has no page-level
 * scroll (it's a fixed-viewport dashboard), so Lenis is scoped to the
 * individual panels that actually scroll internally (the village risk
 * panel's factor list, the priority village list), matching how Lenis is
 * meant to be used for anything other than a full-page scroll experience.
 *
 * Returns a ref to attach to the scrollable element.
 */
export default function useSmoothScroll() {
  const ref = useRef(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;

    const lenis = new Lenis({
      wrapper: el,
      content: el,
      duration: 0.9,
      smoothWheel: true,
      // Keep touch scrolling native on mobile — Lenis's touch smoothing
      // fights with the OS's own momentum scroll and feels worse, not
      // better, on phones.
      syncTouch: false,
    });

    let frameId;
    function raf(time) {
      lenis.raf(time);
      frameId = requestAnimationFrame(raf);
    }
    frameId = requestAnimationFrame(raf);

    return () => {
      cancelAnimationFrame(frameId);
      lenis.destroy();
    };
  }, []);

  return ref;
}
