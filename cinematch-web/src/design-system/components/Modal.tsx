"use client";

import * as React from "react";
import { type ReactNode, type HTMLAttributes, useEffect, useRef, useCallback } from "react";
import { createPortal } from "react-dom";
import { motion, AnimatePresence } from "framer-motion";
import { spring } from "@/lib/motion";
import { glassStyles, typographyStyles } from "../utils/styles";
import { IconClose } from "@/components/shared/icons";

// ISP: small, focused interfaces — clients depend only on what they use
interface ModalCoreProps {
  isOpen: boolean;
  onClose: () => void;
  children: ReactNode;
}
interface ModalHeaderProps {
  title?: ReactNode;
  description?: string;
  showCloseButton?: boolean;
  hideHeader?: boolean;
}
interface ModalBehaviorProps {
  closeOnOverlayClick?: boolean;
  closeOnEscape?: boolean;
}
interface ModalStyleProps {
  size?: "sm" | "md" | "lg" | "xl" | "full";
  variant?: "default" | "confirmation" | "bottom-sheet";
  footer?: ReactNode;
}
export interface ModalProps extends Omit<HTMLAttributes<HTMLDivElement>, "children" | "title">, ModalCoreProps, ModalHeaderProps, ModalBehaviorProps, ModalStyleProps {}

const sizeStyles: Record<Exclude<ModalProps["size"], undefined>, React.CSSProperties> = {
  sm: { maxWidth: "360px" },
  md: { maxWidth: "480px" },
  lg: { maxWidth: "640px" },
  xl: { maxWidth: "800px" },
  full: { maxWidth: "calc(100vw - 32px)", width: "calc(100vw - 32px)" },
};

const variantStyles: Record<Exclude<ModalProps["variant"], undefined>, React.CSSProperties> = {
  default: { borderRadius: "var(--radius-modal)" },
  confirmation: { borderRadius: "var(--radius-modal)", maxWidth: "400px" },
  "bottom-sheet": { borderRadius: "var(--radius-2xl) var(--radius-2xl) 0 0", maxWidth: "100%", width: "100%", margin: 0, maxHeight: "85vh" },
};

export function Modal({
  isOpen,
  onClose,
  title,
  description,
  children,
  size = "md",
  variant = "default",
  closeOnOverlayClick = true,
  closeOnEscape = true,
  showCloseButton = true,
  footer,
  hideHeader = false,
  className,
}: ModalProps) {
  const contentRef = useRef<HTMLDivElement>(null);
  const previousActiveElement = useRef<HTMLElement | null>(null);

  const handleKeyDown = useCallback(
    (e: KeyboardEvent) => {
      if (!closeOnEscape) return;
      if (e.key === "Escape") {
        onClose();
      }
      if (e.key === "Tab") {
        const focusableElements = contentRef.current?.querySelectorAll<HTMLElement>(
          'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
        );
        if (focusableElements?.length) {
          const firstElement = focusableElements[0];
          const lastElement = focusableElements[focusableElements.length - 1];
          if (e.shiftKey && document.activeElement === firstElement) {
            e.preventDefault();
            lastElement.focus();
          } else if (!e.shiftKey && document.activeElement === lastElement) {
            e.preventDefault();
            firstElement.focus();
          }
        }
      }
    },
    [closeOnEscape, onClose]
  );

  useEffect(() => {
    if (isOpen) {
      previousActiveElement.current = document.activeElement as HTMLElement;
      document.addEventListener("keydown", handleKeyDown);
      document.body.style.overflow = "hidden";
      setTimeout(() => contentRef.current?.focus(), 0);
    }
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
      document.body.style.overflow = "";
      previousActiveElement.current?.focus();
    };
  }, [isOpen, handleKeyDown]);

  if (!isOpen) return null;

  const modalContent = (
    <AnimatePresence>
      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        exit={{ opacity: 0 }}
        transition={{ duration: 0.2, ease: "easeOut" }}
        style={{
          position: "fixed",
          inset: 0,
          zIndex: 100,
          background: "rgba(6, 6, 10, 0.55)",
          backdropFilter: "blur(16px) saturate(1.2)",
          WebkitBackdropFilter: "blur(16px) saturate(1.2)",
          display: "flex",
          alignItems: variant === "bottom-sheet" ? "flex-end" : "center",
          justifyContent: "center",
          padding: "24px",
          overflowY: "auto",
        }}
        onClick={closeOnOverlayClick ? onClose : undefined}
        role="presentation"
      >
        <motion.div
          ref={contentRef}
          initial={{ opacity: 0, scale: 0.96, y: variant === "bottom-sheet" ? 40 : 20 }}
          animate={{ opacity: 1, scale: 1, y: 0 }}
          exit={{ opacity: 0, scale: 0.96, y: variant === "bottom-sheet" ? 40 : 20 }}
          transition={{ ...spring.smooth, opacity: { duration: 0.2, ease: "easeOut" } }}
          style={{
            ...glassStyles.modal,
            ...sizeStyles[size],
            ...variantStyles[variant],
            width: "100%",
            maxHeight: variant === "bottom-sheet" ? "85vh" : "90vh",
            overflow: "hidden",
            display: "flex",
            flexDirection: "column",
          }}
          tabIndex={-1}
          onClick={(e) => e.stopPropagation()}
          role="dialog"
          aria-modal="true"
          aria-labelledby={title ? "modal-title" : undefined}
          aria-describedby={description ? "modal-description" : undefined}
          className={className}
        >
          {!hideHeader && (title || showCloseButton) && (
            <div
              style={{
                display: "flex",
                alignItems: description ? "flex-start" : "center",
                justifyContent: "space-between",
                padding: "18px 24px",
                borderBottom: "1px solid var(--hairline)",
                flexShrink: 0,
              }}
            >
              <div style={{ flex: 1, paddingRight: "var(--s-4)" }}>
                {title && (
                  <h2
                    id="modal-title"
                    style={{
                      fontSize: "20px",
                      fontWeight: 700,
                      letterSpacing: "-0.025em",
                      color: "var(--color-text-primary)",
                      margin: 0,
                      lineHeight: 1.25,
                    }}
                  >
                    {title}
                  </h2>
                )}
                {description && <p id="modal-description" style={{ ...typographyStyles.meta, margin: "var(--s-1) 0 0" }}>{description}</p>}
              </div>
              {showCloseButton && (
                <button
                  type="button"
                  onClick={onClose}
                  aria-label="Close"
                  style={{
                    width: 32,
                    height: 32,
                    borderRadius: "50%",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    color: "var(--color-text-secondary)",
                    cursor: "pointer",
                    padding: 0,
                    flexShrink: 0,
                    background: "rgba(255, 255, 255, 0.08)",
                    border: "1px solid rgba(255, 255, 255, 0.14)",
                    backdropFilter: "blur(20px) saturate(1.4)",
                    WebkitBackdropFilter: "blur(20px) saturate(1.4)",
                    transition: "all var(--dur-fast) var(--ease-out)",
                  }}
                  onMouseEnter={(e) => {
                    e.currentTarget.style.background = "rgba(255, 255, 255, 0.16)";
                    e.currentTarget.style.color = "#ffffff";
                    e.currentTarget.style.borderColor = "rgba(255, 255, 255, 0.28)";
                  }}
                  onMouseLeave={(e) => {
                    e.currentTarget.style.background = "rgba(255, 255, 255, 0.08)";
                    e.currentTarget.style.color = "var(--color-text-secondary)";
                    e.currentTarget.style.borderColor = "rgba(255, 255, 255, 0.14)";
                  }}
                >
                  <IconClose size={14} />
                </button>
              )}
            </div>
          )}

          <div
            style={{
              flex: 1,
              overflowY: "auto",
              padding: hideHeader ? "var(--s-6)" : "var(--s-5) var(--s-6)",
              WebkitOverflowScrolling: "touch",
            }}
          >
            {children}
          </div>

          {footer && (
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "flex-end",
                gap: "var(--s-3)",
                padding: "var(--s-4) var(--s-6)",
                borderTop: "1px solid var(--hairline)",
                flexShrink: 0,
              }}
            >
              {footer}
            </div>
          )}
        </motion.div>
      </motion.div>
    </AnimatePresence>
  );

  if (typeof window === "undefined") return null;
  return createPortal(modalContent, document.body);
}