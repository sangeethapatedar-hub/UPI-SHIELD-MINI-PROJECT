import { useEffect, useRef, useState } from "react";

export function useInViewOnce(threshold = 0.16) {
  const ref = useRef(null);
  const [inView, setInView] = useState(false);

  useEffect(() => {
    const el = ref.current;
    if (!el) return undefined;

    if (typeof IntersectionObserver === "undefined") {
      setInView(true);
      return undefined;
    }

    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setInView(true);
          observer.disconnect();
        }
      },
      { threshold },
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, [threshold]);

  return [ref, inView];
}

export function SectionReveal({ children, className = "", delay = 0, id }) {
  const [ref, inView] = useInViewOnce(0.12);
  return (
    <section
      id={id}
      ref={ref}
      style={{ transitionDelay: `${delay}ms` }}
      className={`transition-all duration-700 ease-out motion-reduce:transform-none motion-reduce:opacity-100 motion-reduce:transition-none ${
        inView ? "translate-y-0 opacity-100" : "translate-y-6 opacity-0"
      } ${className}`}
    >
      {children}
    </section>
  );
}

export function LetterReveal({ text, as: Tag = "h1", className = "", delayPerChar = 22 }) {
  const [ref, inView] = useInViewOnce(0.2);
  const [reduced, setReduced] = useState(false);

  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReduced(mq.matches);
    const handler = (e) => setReduced(e.matches);
    mq.addEventListener("change", handler);
    return () => mq.removeEventListener("change", handler);
  }, []);

  if (reduced) {
    return <Tag className={className}>{text}</Tag>;
  }

  let charIndex = 0;
  const words = text.split(" ");

  return (
    <Tag ref={ref} className={className} aria-label={text}>
      {words.map((word, wIdx) => (
        <span key={`${word}-${wIdx}`} className="inline-block whitespace-nowrap">
          {word.split("").map((char, cIdx) => {
            const idx = charIndex;
            charIndex += 1;
            return (
              <span
                key={`${char}-${cIdx}`}
                aria-hidden="true"
                style={{ transitionDelay: `${Math.min(idx * delayPerChar, 650)}ms` }}
                className={`inline-block transition-all duration-500 ease-out ${
                  inView ? "translate-y-0 opacity-100" : "translate-y-3 opacity-0"
                }`}
              >
                {char}
              </span>
            );
          })}
          {wIdx < words.length - 1 ? "\u00A0" : ""}
        </span>
      ))}
    </Tag>
  );
}

export function AnimatedNumber({ target, prefix = "", suffix = "", decimals = 0, duration = 1200 }) {
  const [ref, inView] = useInViewOnce(0.25);
  const [display, setDisplay] = useState(target);

  useEffect(() => {
    if (!inView) return undefined;
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    if (mq.matches) {
      setDisplay(target);
      return undefined;
    }

    let start = null;
    let raf = null;

    function tick(ts) {
      if (start === null) start = ts;
      const progress = Math.min(1, (ts - start) / duration);
      const eased = 1 - Math.pow(1 - progress, 3);
      setDisplay(target * eased);
      if (progress < 1) {
        raf = window.requestAnimationFrame(tick);
      } else {
        setDisplay(target);
      }
    }

    raf = window.requestAnimationFrame(tick);
    return () => {
      if (raf !== null) window.cancelAnimationFrame(raf);
    };
  }, [inView, target, duration]);

  const formatted =
    decimals > 0
      ? display.toFixed(decimals)
      : Math.round(display).toLocaleString("en-IN");

  return (
    <span ref={ref}>
      {prefix}
      {formatted}
      {suffix}
    </span>
  );
}
