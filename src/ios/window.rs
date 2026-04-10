//! iOS Window implementation using UIWindow and UIViewController.
//!
//! iOS windows are fundamentally different from desktop windows:
//! - Always fullscreen (or split-screen on iPad)
//! - No title bar or window chrome
//! - Touch-based input
//! - Safe area insets for notch/home indicator
//!
//! The window is backed by a UIWindow containing a UIViewController
//! whose view hosts a CAMetalLayer. Rendering is performed by
//! `gpui_wgpu::WgpuRenderer` which drives wgpu over the Metal backend.

use super::events::*;
use super::IosDisplay;
use crate::momentum::{MomentumScroller, VelocityTracker};
use gpui::{
    point, px, size, AnyWindowHandle, AtlasKey, AtlasTextureId, AtlasTextureKind, AtlasTile,
    Bounds, Capslock, DevicePixels, DispatchEventResult, GpuSpecs, Modifiers, Pixels,
    PlatformAtlas, PlatformDisplay, PlatformInput, PlatformInputHandler, PlatformWindow, Point,
    PromptButton, PromptLevel, RequestFrameOptions, Scene, Size, TileId, WindowAppearance,
    WindowBackgroundAppearance, WindowBounds, WindowControlArea, WindowParams,
};
use gpui_wgpu::{GpuContext, WgpuContext, WgpuRenderer, WgpuSurfaceConfig};
use objc::{
    class,
    declare::ClassDecl,
    msg_send,
    runtime::{Class, Object, Sel, YES},
    sel, sel_impl,
};
use parking_lot::Mutex;
use raw_window_handle::{
    HasDisplayHandle, HasWindowHandle, UiKitDisplayHandle, UiKitWindowHandle,
};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    ffi::c_void,
    ptr::{self, NonNull},
    rc::Rc,
    sync::Arc,
};

const GPUI_WINDOW_IVAR: &str = "gpui_window_ptr";

/// Lightweight window handle for wgpu surface creation.
/// Stores the raw UIView pointer needed by wgpu to create a Metal surface.
/// Implements the traits required by `WgpuRenderer::new`.
#[derive(Debug, Clone, Copy)]
struct RawIosWindow {
    view: *mut c_void,
}

unsafe impl Send for RawIosWindow {}
unsafe impl Sync for RawIosWindow {}

impl HasWindowHandle for RawIosWindow {
    fn window_handle(
        &self,
    ) -> std::result::Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError>
    {
        let view =
            NonNull::new(self.view).ok_or(raw_window_handle::HandleError::Unavailable)?;
        let handle = UiKitWindowHandle::new(view);
        Ok(unsafe { raw_window_handle::WindowHandle::borrow_raw(handle.into()) })
    }
}

impl HasDisplayHandle for RawIosWindow {
    fn display_handle(
        &self,
    ) -> std::result::Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError>
    {
        let handle = UiKitDisplayHandle::new();
        Ok(unsafe { raw_window_handle::DisplayHandle::borrow_raw(handle.into()) })
    }
}

static METAL_VIEW_CLASS_REGISTERED: std::sync::Once = std::sync::Once::new();
static VC_CLASS_REGISTERED: std::sync::Once = std::sync::Once::new();
static TEXT_INPUT_VIEW_CLASS_REGISTERED: std::sync::Once = std::sync::Once::new();
static TEXT_POSITION_CLASS_REGISTERED: std::sync::Once = std::sync::Once::new();
static TEXT_RANGE_CLASS_REGISTERED: std::sync::Once = std::sync::Once::new();

/// Global storage for the current status bar style.
/// 0 = default (dark content), 1 = light content.
/// Accessed from the main thread only.
static STATUS_BAR_STYLE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Register a custom UIViewController subclass that allows overriding
/// `preferredStatusBarStyle` at runtime.
fn register_view_controller_class() -> &'static Class {
    VC_CLASS_REGISTERED.call_once(|| {
        let superclass = class!(UIViewController);
        let mut decl = ClassDecl::new("GPUIViewController", superclass).unwrap();

        // Override preferredStatusBarStyle
        extern "C" fn preferred_status_bar_style(_this: &Object, _sel: Sel) -> isize {
            let style = STATUS_BAR_STYLE.load(std::sync::atomic::Ordering::Relaxed);
            if style == 1 {
                1 // UIStatusBarStyleLightContent
            } else {
                3 // UIStatusBarStyleDarkContent (iOS 13+)
            }
        }

        // Override viewDidLayoutSubviews — called by UIKit on rotation,
        // split-screen changes, and any other layout pass.
        extern "C" fn view_did_layout_subviews(this: &Object, _sel: Sel) {
            // Call super
            unsafe {
                let superclass = class!(UIViewController);
                let _: () = msg_send![super(this, superclass), viewDidLayoutSubviews];
            }

            // Notify all registered GPUI windows about the layout change.
            if let Some(wrapper) = super::ffi::IOS_WINDOW_LIST.get() {
                unsafe {
                    let windows = &*wrapper.0.get();
                    for &window_ptr in windows.iter() {
                        if !window_ptr.is_null() {
                            let window = &*window_ptr;
                            window.handle_layout_change();
                        }
                    }
                }
            }
        }

        unsafe {
            decl.add_method(
                sel!(preferredStatusBarStyle),
                preferred_status_bar_style as extern "C" fn(&Object, Sel) -> isize,
            );
            decl.add_method(
                sel!(viewDidLayoutSubviews),
                view_did_layout_subviews as extern "C" fn(&Object, Sel),
            );
        }

        decl.register();
    });

    class!(GPUIViewController)
}

/// Set the iOS status bar content style (light or dark text/icons).
///
/// This updates the stored style and asks the root view controller
/// to re-query `preferredStatusBarStyle`.
pub fn set_status_bar_style(style: crate::StatusBarContentStyle) {
    use crate::StatusBarContentStyle;

    let value = match style {
        StatusBarContentStyle::Light => 1,
        StatusBarContentStyle::Dark => 0,
    };
    STATUS_BAR_STYLE.store(value, std::sync::atomic::Ordering::Relaxed);

    // Ask UIKit to re-query the status bar style
    unsafe {
        if let Some(wrapper) = super::ffi::IOS_WINDOW_LIST.get() {
            let windows = &*wrapper.0.get();
            if let Some(&window_ptr) = windows.last() {
                if !window_ptr.is_null() {
                    let window = &*window_ptr;
                    let vc = window.view_controller;
                    if !vc.is_null() {
                        let _: () = msg_send![vc, setNeedsStatusBarAppearanceUpdate];
                    }
                }
            }
        }
    }
}

/// Register a custom UIView subclass that uses CAMetalLayer as its backing layer.
/// This is required for Metal rendering on iOS.
fn register_metal_view_class() -> &'static Class {
    METAL_VIEW_CLASS_REGISTERED.call_once(|| {
        let superclass = class!(UIView);
        let mut decl = ClassDecl::new("GPUIMetalView", superclass).unwrap();

        // Add ivar to store window pointer for touch handling
        decl.add_ivar::<*mut std::ffi::c_void>(GPUI_WINDOW_IVAR);

        // Override layerClass to return CAMetalLayer
        extern "C" fn layer_class(_self: &Class, _sel: Sel) -> *const Class {
            class!(CAMetalLayer) as *const Class
        }

        // Tap-to-dismiss: called by a UITapGestureRecognizer to hide the
        // keyboard when tapping outside an input field.  Uses endEditing:YES
        // which respects the responder chain — doesn't interfere with text
        // selection or the edit menu.
        //
        // Also dispatches a synthetic Escape key through GPUI's input callback
        // so the focused element blurs (GPUI's focus system is independent of
        // UIKit's first-responder chain).
        extern "C" fn handle_tap_to_dismiss(this: &Object, _sel: Sel, _gesture: *mut Object) {
            unsafe {
                let _: () = msg_send![this, endEditing: YES];

                let window_ptr: *mut std::ffi::c_void = *this.get_ivar(GPUI_WINDOW_IVAR);
                if !window_ptr.is_null() {
                    let window = &*(window_ptr as *const IosWindow);
                    // Send Escape to GPUI so the focused input blurs
                    let keystroke = gpui::Keystroke {
                        modifiers: Modifiers::default(),
                        key: "escape".to_string(),
                        key_char: None,
                    };
                    let event = PlatformInput::KeyDown(gpui::KeyDownEvent {
                        keystroke,
                        is_held: false,
                        prefer_character_input: false,
                    });
                    if let Some(callback) = window.input_callback.borrow_mut().as_mut() {
                        callback(event);
                    }
                }
            }
        }

        // Touch handling methods
        extern "C" fn touches_began(
            this: &mut Object,
            _sel: Sel,
            touches: *mut Object,
            event: *mut Object,
        ) {
            handle_touches(this, touches, event);
        }

        extern "C" fn touches_moved(
            this: &mut Object,
            _sel: Sel,
            touches: *mut Object,
            event: *mut Object,
        ) {
            handle_touches(this, touches, event);
        }

        extern "C" fn touches_ended(
            this: &mut Object,
            _sel: Sel,
            touches: *mut Object,
            event: *mut Object,
        ) {
            handle_touches(this, touches, event);
        }

        extern "C" fn touches_cancelled(
            this: &mut Object,
            _sel: Sel,
            touches: *mut Object,
            event: *mut Object,
        ) {
            handle_touches(this, touches, event);
        }

        unsafe {
            // Add class method for layerClass
            decl.add_class_method(
                sel!(layerClass),
                layer_class as extern "C" fn(&Class, Sel) -> *const Class,
            );

            // Tap-to-dismiss keyboard
            decl.add_method(
                sel!(handleTapToDismiss:),
                handle_tap_to_dismiss as extern "C" fn(&Object, Sel, *mut Object),
            );

            // Add touch handling instance methods
            decl.add_method(
                sel!(touchesBegan:withEvent:),
                touches_began as extern "C" fn(&mut Object, Sel, *mut Object, *mut Object),
            );
            decl.add_method(
                sel!(touchesMoved:withEvent:),
                touches_moved as extern "C" fn(&mut Object, Sel, *mut Object, *mut Object),
            );
            decl.add_method(
                sel!(touchesEnded:withEvent:),
                touches_ended as extern "C" fn(&mut Object, Sel, *mut Object, *mut Object),
            );
            decl.add_method(
                sel!(touchesCancelled:withEvent:),
                touches_cancelled as extern "C" fn(&mut Object, Sel, *mut Object, *mut Object),
            );
        }

        decl.register();
    });

    class!(GPUIMetalView)
}

// ──────────────────────────────────────────────────────────────────────────────
// GPUITextPosition / GPUITextRange — UITextPosition/UITextRange subclasses
// that carry an integer index for bridging with PlatformInputHandler.
// ──────────────────────────────────────────────────────────────────────────────

const TEXT_POS_INDEX_IVAR: &str = "_index";
const TEXT_RANGE_START_IVAR: &str = "_start";
const TEXT_RANGE_END_IVAR: &str = "_end";

fn register_text_position_class() -> &'static Class {
    use objc2::runtime::{AnyClass, ClassBuilder as ObjcClassBuilder};

    TEXT_POSITION_CLASS_REGISTERED.call_once(|| {
        let superclass = AnyClass::get(c"UITextPosition").unwrap();
        let mut builder = ObjcClassBuilder::new(c"GPUITextPosition", superclass).unwrap();
        builder.add_ivar::<isize>(c"_index");
        let _ = builder.register();
    });
    class!(GPUITextPosition)
}

// GPUITextRange method implementations (at module scope for HRTB lifetime compat)
mod text_range_methods {
    use super::*;
    use objc2::runtime::{AnyObject, Bool as ObjcBool, Sel as Sel2};

    pub extern "C" fn range_is_empty(this: &AnyObject, _sel: Sel2) -> ObjcBool {
        unsafe {
            let s: &isize = ivar_ref(this, TEXT_RANGE_START_IVAR);
            let e: &isize = ivar_ref(this, TEXT_RANGE_END_IVAR);
            ObjcBool::new(s == e)
        }
    }

    pub extern "C" fn range_start(this: &AnyObject, _sel: Sel2) -> *mut AnyObject {
        unsafe {
            let s: &isize = ivar_ref(this, TEXT_RANGE_START_IVAR);
            make_text_position(*s) as *mut AnyObject
        }
    }

    pub extern "C" fn range_end(this: &AnyObject, _sel: Sel2) -> *mut AnyObject {
        unsafe {
            let e: &isize = ivar_ref(this, TEXT_RANGE_END_IVAR);
            make_text_position(*e) as *mut AnyObject
        }
    }
}

fn register_text_range_class() -> &'static Class {
    use objc2::runtime::{AnyClass, ClassBuilder as ObjcClassBuilder};

    TEXT_RANGE_CLASS_REGISTERED.call_once(|| {
        let superclass = AnyClass::get(c"UITextRange").unwrap();
        let mut builder = ObjcClassBuilder::new(c"GPUITextRange", superclass).unwrap();
        builder.add_ivar::<isize>(c"_start");
        builder.add_ivar::<isize>(c"_end");

        unsafe {
            builder.add_method(
                objc2::sel!(isEmpty),
                text_range_methods::range_is_empty as extern "C" fn(_, _) -> _,
            );
            builder.add_method(
                objc2::sel!(start),
                text_range_methods::range_start as extern "C" fn(_, _) -> _,
            );
            builder.add_method(
                objc2::sel!(end),
                text_range_methods::range_end as extern "C" fn(_, _) -> _,
            );
        }

        let _ = builder.register();
    });
    class!(GPUITextRange)
}

/// Create a GPUITextPosition with the given UTF-16 index.
unsafe fn make_text_position(index: isize) -> *mut Object {
    let cls = register_text_position_class();
    let obj: *mut Object = msg_send![cls, alloc];
    let obj: *mut Object = msg_send![obj, init];
    (&mut *obj).set_ivar::<isize>(TEXT_POS_INDEX_IVAR, index);
    obj
}

/// Create a GPUITextRange with the given UTF-16 start/end indices.
unsafe fn make_text_range(start: isize, end: isize) -> *mut Object {
    let cls = register_text_range_class();
    let obj: *mut Object = msg_send![cls, alloc];
    let obj: *mut Object = msg_send![obj, init];
    (&mut *obj).set_ivar::<isize>(TEXT_RANGE_START_IVAR, start);
    (&mut *obj).set_ivar::<isize>(TEXT_RANGE_END_IVAR, end);
    obj
}

/// Extract the UTF-16 index from a GPUITextPosition (or UITextPosition).
unsafe fn position_index(pos: *mut Object) -> isize {
    if pos.is_null() {
        return 0;
    }
    *(&*pos).get_ivar::<isize>(TEXT_POS_INDEX_IVAR)
}

/// Extract start..end from a GPUITextRange as a Rust Range<usize>.
unsafe fn range_to_rust(range: *mut Object) -> std::ops::Range<usize> {
    if range.is_null() {
        return 0..0;
    }
    let s: isize = *(&*range).get_ivar::<isize>(TEXT_RANGE_START_IVAR);
    let e: isize = *(&*range).get_ivar::<isize>(TEXT_RANGE_END_IVAR);
    (s.max(0) as usize)..(e.max(0) as usize)
}

// ──────────────────────────────────────────────────────────────────────────────
// with_input_handler — safe borrow helper (mirrors macOS pattern)
// ──────────────────────────────────────────────────────────────────────────────

/// Temporarily take the input handler out of its RefCell, call the closure,
/// and restore it.  If no handler is installed (or a nested call occurs),
/// returns `None`.
fn with_input_handler<F, R>(window: &IosWindow, f: F) -> Option<R>
where
    F: FnOnce(&mut PlatformInputHandler) -> R,
{
    let mut handler = window.input_handler.borrow_mut().take()?;
    let result = f(&mut handler);
    *window.input_handler.borrow_mut() = Some(handler);
    Some(result)
}

// ──────────────────────────────────────────────────────────────────────────────
// GPUITextInputView — UIKeyInput + UITextInput
// ──────────────────────────────────────────────────────────────────────────────

// ── GPUITextInputView method implementations ─────────────────────────────────
// Defined at module scope (not inside a closure) so that `extern "C" fn`
// signatures get universal lifetimes (`for<'a>`) required by objc2's
// MethodImplementation trait.
mod text_input_methods {
    use super::*;
    use objc2::runtime::{AnyClass, AnyObject, Bool as ObjcBool, Sel as Sel2};
    use objc2_core_foundation::{CGPoint as CG2Point, CGRect as CG2Rect, CGSize as CG2Size};

    // UIKeyInput
    pub extern "C" fn has_text(_: &AnyObject, _: Sel2) -> ObjcBool { ObjcBool::YES }
    pub extern "C" fn insert_text(this: &AnyObject, _: Sel2, text: *mut AnyObject) {
        unsafe {
            let Some(win) = ios_window_from_obj2(this) else { return };
            if text.is_null() { return; }
            win.handle_text_input(text as *mut Object);
        }
    }
    pub extern "C" fn delete_backward(this: &AnyObject, _: Sel2) {
        unsafe {
            let Some(win) = ios_window_from_obj2(this) else { return };
            win.handle_delete_backward();
        }
    }
    pub extern "C" fn can_become_first_responder(_: &AnyObject, _: Sel2) -> ObjcBool { ObjcBool::YES }

    // UITextInputTraits
    pub extern "C" fn get_keyboard_type(this: &AnyObject, _: Sel2) -> isize {
        unsafe { *ivar_ref::<isize>(this, "_keyboardType") }
    }
    pub extern "C" fn set_keyboard_type(this: &AnyObject, _: Sel2, v: isize) {
        unsafe { ivar_set(this, "_keyboardType", v); }
    }
    pub extern "C" fn get_autocorrection_type(this: &AnyObject, _: Sel2) -> isize {
        unsafe { *ivar_ref::<isize>(this, "_autocorrectionType") }
    }
    pub extern "C" fn set_autocorrection_type(this: &AnyObject, _: Sel2, v: isize) {
        unsafe { ivar_set(this, "_autocorrectionType", v); }
    }
    pub extern "C" fn get_autocapitalization_type(this: &AnyObject, _: Sel2) -> isize {
        unsafe { *ivar_ref::<isize>(this, "_autocapitalizationType") }
    }
    pub extern "C" fn set_autocapitalization_type(this: &AnyObject, _: Sel2, v: isize) {
        unsafe { ivar_set(this, "_autocapitalizationType", v); }
    }

    // UITextInput — text queries & manipulation
    pub extern "C" fn get_selected_text_range(this: &AnyObject, _: Sel2) -> *mut AnyObject {
        unsafe {
            let Some(win) = ios_window_from_obj2(this) else { return ptr::null_mut() };
            let Some(sel) = with_input_handler(win, |h| h.selected_text_range(false)) else {
                return ptr::null_mut();
            };
            let Some(sel) = sel else { return ptr::null_mut() };
            make_text_range(sel.range.start as isize, sel.range.end as isize) as *mut AnyObject
        }
    }
    pub extern "C" fn set_selected_text_range(this: &AnyObject, _: Sel2, range: *mut AnyObject) {
        unsafe {
            let Some(win) = ios_window_from_obj2(this) else { return };
            let r = range_to_rust(range as *mut Object);
            with_input_handler(win, |h| {
                h.replace_and_mark_text_in_range(Some(r.clone()), "", None);
                h.unmark_text();
            });
        }
    }
    pub extern "C" fn get_marked_text_range(this: &AnyObject, _: Sel2) -> *mut AnyObject {
        unsafe {
            let Some(win) = ios_window_from_obj2(this) else { return ptr::null_mut() };
            match with_input_handler(win, |h| h.marked_text_range()).flatten() {
                Some(r) => make_text_range(r.start as isize, r.end as isize) as *mut AnyObject,
                None => ptr::null_mut(),
            }
        }
    }
    pub extern "C" fn get_marked_text_style(_: &AnyObject, _: Sel2) -> *mut AnyObject { ptr::null_mut() }
    pub extern "C" fn set_marked_text_style(_: &AnyObject, _: Sel2, _s: *mut AnyObject) {}
    pub extern "C" fn set_marked_text(this: &AnyObject, _: Sel2, text: *mut AnyObject, sel_range: objc2_foundation::NSRange) {
        unsafe {
            let Some(win) = ios_window_from_obj2(this) else { return };
            let text_str = nsstring_to_rust(text as *mut Object);
            let sel = sel_range.location..(sel_range.location + sel_range.length);
            with_input_handler(win, |h| {
                h.replace_and_mark_text_in_range(None, &text_str, Some(sel));
            });
        }
    }
    pub extern "C" fn unmark_text_method(this: &AnyObject, _: Sel2) {
        unsafe {
            let Some(win) = ios_window_from_obj2(this) else { return };
            with_input_handler(win, |h| h.unmark_text());
        }
    }
    pub extern "C" fn text_in_range(this: &AnyObject, _: Sel2, range: *mut AnyObject) -> *mut AnyObject {
        unsafe {
            let Some(win) = ios_window_from_obj2(this) else { return ptr::null_mut() };
            let r = range_to_rust(range as *mut Object);
            match with_input_handler(win, |h| h.text_for_range(r, &mut None)).flatten() {
                Some(s) => rust_to_nsstring(&s) as *mut AnyObject,
                None => ptr::null_mut(),
            }
        }
    }
    pub extern "C" fn replace_range(this: &AnyObject, _: Sel2, range: *mut AnyObject, text: *mut AnyObject) {
        unsafe {
            let Some(win) = ios_window_from_obj2(this) else { return };
            let r = range_to_rust(range as *mut Object);
            let text_str = nsstring_to_rust(text as *mut Object);
            with_input_handler(win, |h| h.replace_text_in_range(Some(r), &text_str));
        }
    }

    // UITextInput — position / range arithmetic
    pub extern "C" fn beginning_of_document(_: &AnyObject, _: Sel2) -> *mut AnyObject {
        unsafe { make_text_position(0) as *mut AnyObject }
    }
    pub extern "C" fn end_of_document(this: &AnyObject, _: Sel2) -> *mut AnyObject {
        unsafe {
            let Some(win) = ios_window_from_obj2(this) else {
                return make_text_position(0) as *mut AnyObject;
            };
            let len = with_input_handler(win, |h| {
                h.text_for_range(0..usize::MAX, &mut None)
                    .map(|s| s.encode_utf16().count())
                    .unwrap_or(0)
            }).unwrap_or(0);
            make_text_position(len as isize) as *mut AnyObject
        }
    }
    pub extern "C" fn text_range_from_positions(_: &AnyObject, _: Sel2, from: *mut AnyObject, to: *mut AnyObject) -> *mut AnyObject {
        unsafe {
            let s = position_index(from as *mut Object);
            let e = position_index(to as *mut Object);
            make_text_range(s, e) as *mut AnyObject
        }
    }
    pub extern "C" fn position_from_offset(_: &AnyObject, _: Sel2, pos: *mut AnyObject, offset: isize) -> *mut AnyObject {
        unsafe {
            let idx = position_index(pos as *mut Object);
            make_text_position((idx + offset).max(0)) as *mut AnyObject
        }
    }
    pub extern "C" fn position_from_direction(_: &AnyObject, _: Sel2, pos: *mut AnyObject, dir: isize, offset: isize) -> *mut AnyObject {
        unsafe {
            let idx = position_index(pos as *mut Object);
            let delta = match dir { 2 => offset, 3 => -offset, _ => 0 };
            make_text_position((idx + delta).max(0)) as *mut AnyObject
        }
    }
    pub extern "C" fn compare_positions(_: &AnyObject, _: Sel2, a: *mut AnyObject, b: *mut AnyObject) -> isize {
        unsafe {
            let ia = position_index(a as *mut Object);
            let ib = position_index(b as *mut Object);
            match ia.cmp(&ib) {
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }
        }
    }
    pub extern "C" fn offset_from_position(_: &AnyObject, _: Sel2, from: *mut AnyObject, to: *mut AnyObject) -> isize {
        unsafe { position_index(to as *mut Object) - position_index(from as *mut Object) }
    }

    // UITextInput — geometry
    pub extern "C" fn first_rect_for_range(this: &AnyObject, _: Sel2, range: *mut AnyObject) -> CG2Rect {
        unsafe {
            let zero = CG2Rect::new(CG2Point::new(0.0, 0.0), CG2Size::new(0.0, 0.0));
            let Some(win) = ios_window_from_obj2(this) else { return zero };
            let r = range_to_rust(range as *mut Object);
            match with_input_handler(win, |h| h.bounds_for_range(r)).flatten() {
                Some(b) => {
                    let s = win.scale_factor.get() as f64;
                    CG2Rect::new(
                        CG2Point::new(f32::from(b.origin.x) as f64 / s, f32::from(b.origin.y) as f64 / s),
                        CG2Size::new(f32::from(b.size.width) as f64 / s, f32::from(b.size.height) as f64 / s),
                    )
                }
                None => zero,
            }
        }
    }
    pub extern "C" fn caret_rect_for_position(this: &AnyObject, _: Sel2, pos: *mut AnyObject) -> CG2Rect {
        unsafe {
            let zero = CG2Rect::new(CG2Point::new(0.0, 0.0), CG2Size::new(0.0, 0.0));
            let Some(win) = ios_window_from_obj2(this) else { return zero };
            let idx = position_index(pos as *mut Object) as usize;
            match with_input_handler(win, |h| h.bounds_for_range(idx..idx)).flatten() {
                Some(b) => {
                    let s = win.scale_factor.get() as f64;
                    CG2Rect::new(
                        CG2Point::new(f32::from(b.origin.x) as f64 / s, f32::from(b.origin.y) as f64 / s),
                        CG2Size::new(2.0, f32::from(b.size.height) as f64 / s),
                    )
                }
                None => zero,
            }
        }
    }
    pub extern "C" fn closest_position_to_point(this: &AnyObject, _: Sel2, point: CG2Point) -> *mut AnyObject {
        unsafe {
            let Some(win) = ios_window_from_obj2(this) else {
                return make_text_position(0) as *mut AnyObject;
            };
            let scale = win.scale_factor.get();
            let gp = gpui::point(px(point.x as f32 * scale), px(point.y as f32 * scale));
            let idx = with_input_handler(win, |h| h.character_index_for_point(gp)).flatten().unwrap_or(0);
            make_text_position(idx as isize) as *mut AnyObject
        }
    }
    pub extern "C" fn character_range_at_point(this: &AnyObject, _: Sel2, point: CG2Point) -> *mut AnyObject {
        unsafe {
            let Some(win) = ios_window_from_obj2(this) else { return ptr::null_mut() };
            let scale = win.scale_factor.get();
            let gp = gpui::point(px(point.x as f32 * scale), px(point.y as f32 * scale));
            let idx = with_input_handler(win, |h| h.character_index_for_point(gp)).flatten().unwrap_or(0);
            make_text_range(idx as isize, (idx + 1) as isize) as *mut AnyObject
        }
    }

    // UITextInput — tokenizer & inputDelegate
    pub extern "C" fn tokenizer(this: &AnyObject, _: Sel2) -> *mut AnyObject {
        unsafe {
            let cls = AnyClass::get(c"UITextInputStringTokenizer").unwrap();
            let tok: *mut AnyObject = objc2::msg_send![cls, alloc];
            objc2::msg_send![tok, initWithTextInput: this]
        }
    }
    pub extern "C" fn get_input_delegate(this: &AnyObject, _: Sel2) -> *mut AnyObject {
        unsafe { *ivar_ref::<*mut c_void>(this, "_inputDelegate") as *mut AnyObject }
    }
    pub extern "C" fn set_input_delegate(this: &AnyObject, _: Sel2, d: *mut AnyObject) {
        unsafe { ivar_set(this, "_inputDelegate", d as *mut c_void); }
    }

    // Stubs
    pub extern "C" fn selection_rects_for_range(_: &AnyObject, _: Sel2, _r: *mut AnyObject) -> *mut AnyObject {
        unsafe {
            let cls = AnyClass::get(c"NSArray").unwrap();
            objc2::msg_send![cls, array]
        }
    }
    pub extern "C" fn should_change_text(_: &AnyObject, _: Sel2, _r: *mut AnyObject, _t: *mut AnyObject) -> ObjcBool {
        ObjcBool::YES
    }

    // ── UIResponder actions for copy/paste ────────────────────────────

    /// Tell iOS which edit-menu actions we support.  iOS calls this for
    /// each standard action (copy:, paste:, selectAll:, cut:, etc.) to
    /// decide whether to show the corresponding button.
    pub extern "C" fn can_perform_action(
        this: &AnyObject,
        _: Sel2,
        action: objc2::runtime::Sel,
        _sender: *mut AnyObject,
    ) -> ObjcBool {
        let name = action.name().to_str().unwrap_or("");
        // Support paste always (clipboard may have content), copy/selectAll
        // only when there's a handler with text.
        if name == "paste:" {
            return ObjcBool::YES;
        }
        if name == "copy:" || name == "cut:" || name == "selectAll:" {
            unsafe {
                let Some(win) = ios_window_from_obj2(this) else { return ObjcBool::NO };
                let has_text = with_input_handler(win, |h| {
                    h.selected_text_range(false).is_some()
                }).unwrap_or(false);
                return ObjcBool::new(has_text);
            }
        }
        ObjcBool::NO
    }

    /// paste: — read UIPasteboard.generalPasteboard.string and insert it
    /// through the input handler.
    pub extern "C" fn paste_action(this: &AnyObject, _: Sel2, _sender: *mut AnyObject) {
        unsafe {
            let Some(win) = ios_window_from_obj2(this) else { return };
            let pb: *mut AnyObject = objc2::msg_send![
                AnyClass::get(c"UIPasteboard").unwrap(),
                generalPasteboard
            ];
            let ns_string: *mut AnyObject = objc2::msg_send![pb, string];
            if ns_string.is_null() { return; }
            let text = nsstring_to_rust(ns_string as *mut Object);
            if text.is_empty() { return; }
            with_input_handler(win, |h| {
                h.replace_text_in_range(None, &text);
            });
        }
    }

    /// copy: — read selected text from the handler and write it to
    /// UIPasteboard.
    pub extern "C" fn copy_action(this: &AnyObject, _: Sel2, _sender: *mut AnyObject) {
        unsafe {
            let Some(win) = ios_window_from_obj2(this) else { return };
            let text = with_input_handler(win, |h| {
                let sel = h.selected_text_range(false)?;
                if sel.range.is_empty() { return None; }
                h.text_for_range(sel.range, &mut None)
            }).flatten();
            let Some(text) = text else { return };
            let pb: *mut AnyObject = objc2::msg_send![
                AnyClass::get(c"UIPasteboard").unwrap(),
                generalPasteboard
            ];
            let ns = rust_to_nsstring(&text) as *mut AnyObject;
            let _: () = objc2::msg_send![pb, setString: ns];
        }
    }

    /// cut: — copy then delete selected text.
    pub extern "C" fn cut_action(this: &AnyObject, sel_: Sel2, sender: *mut AnyObject) {
        copy_action(this, sel_, sender);
        unsafe {
            let Some(win) = ios_window_from_obj2(this) else { return };
            with_input_handler(win, |h| {
                let Some(sel) = h.selected_text_range(false) else { return };
                if sel.range.is_empty() { return; }
                h.replace_text_in_range(Some(sel.range), "");
            });
        }
    }

    /// selectAll: — select all text in the field.
    pub extern "C" fn select_all_action(this: &AnyObject, _: Sel2, _sender: *mut AnyObject) {
        unsafe {
            let Some(win) = ios_window_from_obj2(this) else { return };
            with_input_handler(win, |h| {
                let len = h.text_for_range(0..usize::MAX, &mut None)
                    .map(|s| s.encode_utf16().count())
                    .unwrap_or(0);
                if len > 0 {
                    h.replace_and_mark_text_in_range(Some(0..len), "", None);
                    h.unmark_text();
                }
            });
        }
    }
}

/// Register GPUITextInputView — UIView + UIKeyInput + UITextInput.
///
/// All Objective-C class building uses **objc2** (`ClassBuilder`).  Returns
/// an `objc 0.2` `&'static Class` for compat with the rest of the file.
fn register_text_input_view_class() -> &'static Class {
    use objc2::runtime::{
        AnyClass, AnyProtocol,
        ClassBuilder as ObjcClassBuilder,
    };
    use text_input_methods as m;

    TEXT_INPUT_VIEW_CLASS_REGISTERED.call_once(|| {
        let superclass = AnyClass::get(c"UIView").unwrap();
        let mut builder = ObjcClassBuilder::new(c"GPUITextInputView", superclass).unwrap();

        if let Some(p) = AnyProtocol::get(c"UIKeyInput") { builder.add_protocol(p); }
        if let Some(p) = AnyProtocol::get(c"UITextInput") { builder.add_protocol(p); }

        builder.add_ivar::<*mut c_void>(c"gpui_window_ptr");
        builder.add_ivar::<*mut c_void>(c"_inputDelegate");
        builder.add_ivar::<isize>(c"_keyboardType");
        builder.add_ivar::<isize>(c"_autocorrectionType");
        builder.add_ivar::<isize>(c"_autocapitalizationType");

        unsafe {
            // UIKeyInput
            builder.add_method(objc2::sel!(hasText), m::has_text as extern "C" fn(_, _) -> _);
            builder.add_method(objc2::sel!(insertText:), m::insert_text as extern "C" fn(_, _, _));
            builder.add_method(objc2::sel!(deleteBackward), m::delete_backward as extern "C" fn(_, _));
            builder.add_method(objc2::sel!(canBecomeFirstResponder), m::can_become_first_responder as extern "C" fn(_, _) -> _);

            // UITextInputTraits
            builder.add_method(objc2::sel!(keyboardType), m::get_keyboard_type as extern "C" fn(_, _) -> _);
            builder.add_method(objc2::sel!(setKeyboardType:), m::set_keyboard_type as extern "C" fn(_, _, _));
            builder.add_method(objc2::sel!(autocorrectionType), m::get_autocorrection_type as extern "C" fn(_, _) -> _);
            builder.add_method(objc2::sel!(setAutocorrectionType:), m::set_autocorrection_type as extern "C" fn(_, _, _));
            builder.add_method(objc2::sel!(autocapitalizationType), m::get_autocapitalization_type as extern "C" fn(_, _) -> _);
            builder.add_method(objc2::sel!(setAutocapitalizationType:), m::set_autocapitalization_type as extern "C" fn(_, _, _));

            // UITextInput — text manipulation
            builder.add_method(objc2::sel!(selectedTextRange), m::get_selected_text_range as extern "C" fn(_, _) -> _);
            builder.add_method(objc2::sel!(setSelectedTextRange:), m::set_selected_text_range as extern "C" fn(_, _, _));
            builder.add_method(objc2::sel!(markedTextRange), m::get_marked_text_range as extern "C" fn(_, _) -> _);
            builder.add_method(objc2::sel!(markedTextStyle), m::get_marked_text_style as extern "C" fn(_, _) -> _);
            builder.add_method(objc2::sel!(setMarkedTextStyle:), m::set_marked_text_style as extern "C" fn(_, _, _));
            builder.add_method(objc2::sel!(setMarkedText:selectedRange:), m::set_marked_text as extern "C" fn(_, _, _, _));
            builder.add_method(objc2::sel!(unmarkText), m::unmark_text_method as extern "C" fn(_, _));
            builder.add_method(objc2::sel!(textInRange:), m::text_in_range as extern "C" fn(_, _, _) -> _);
            builder.add_method(objc2::sel!(replaceRange:withText:), m::replace_range as extern "C" fn(_, _, _, _));

            // UITextInput — position/range arithmetic
            builder.add_method(objc2::sel!(beginningOfDocument), m::beginning_of_document as extern "C" fn(_, _) -> _);
            builder.add_method(objc2::sel!(endOfDocument), m::end_of_document as extern "C" fn(_, _) -> _);
            builder.add_method(objc2::sel!(textRangeFromPosition:toPosition:), m::text_range_from_positions as extern "C" fn(_, _, _, _) -> _);
            builder.add_method(objc2::sel!(positionFromPosition:offset:), m::position_from_offset as extern "C" fn(_, _, _, _) -> _);
            builder.add_method(objc2::sel!(positionFromPosition:inDirection:offset:), m::position_from_direction as extern "C" fn(_, _, _, _, _) -> _);
            builder.add_method(objc2::sel!(comparePosition:toPosition:), m::compare_positions as extern "C" fn(_, _, _, _) -> _);
            builder.add_method(objc2::sel!(offsetFromPosition:toPosition:), m::offset_from_position as extern "C" fn(_, _, _, _) -> _);

            // UITextInput — geometry
            builder.add_method(objc2::sel!(firstRectForRange:), m::first_rect_for_range as extern "C" fn(_, _, _) -> _);
            builder.add_method(objc2::sel!(caretRectForPosition:), m::caret_rect_for_position as extern "C" fn(_, _, _) -> _);
            builder.add_method(objc2::sel!(closestPositionToPoint:), m::closest_position_to_point as extern "C" fn(_, _, _) -> _);
            builder.add_method(objc2::sel!(characterRangeAtPoint:), m::character_range_at_point as extern "C" fn(_, _, _) -> _);

            // UITextInput — tokenizer & inputDelegate
            builder.add_method(objc2::sel!(tokenizer), m::tokenizer as extern "C" fn(_, _) -> _);
            builder.add_method(objc2::sel!(inputDelegate), m::get_input_delegate as extern "C" fn(_, _) -> _);
            builder.add_method(objc2::sel!(setInputDelegate:), m::set_input_delegate as extern "C" fn(_, _, _));

            // Stubs
            builder.add_method(objc2::sel!(selectionRectsForRange:), m::selection_rects_for_range as extern "C" fn(_, _, _) -> _);
            builder.add_method(objc2::sel!(shouldChangeTextInRange:replacementText:), m::should_change_text as extern "C" fn(_, _, _, _) -> _);

            // UIResponder actions — copy/paste/cut/selectAll
            builder.add_method(objc2::sel!(canPerformAction:withSender:), m::can_perform_action as extern "C" fn(_, _, _, _) -> _);
            builder.add_method(objc2::sel!(paste:), m::paste_action as extern "C" fn(_, _, _));
            builder.add_method(objc2::sel!(copy:), m::copy_action as extern "C" fn(_, _, _));
            builder.add_method(objc2::sel!(cut:), m::cut_action as extern "C" fn(_, _, _));
            builder.add_method(objc2::sel!(selectAll:), m::select_all_action as extern "C" fn(_, _, _));
        }

        let _ = builder.register();
    });

    class!(GPUITextInputView)
}

// ── objc2 ivar helpers ───────────────────────────────────────────────────────
//
// objc2's AnyObject doesn't expose get_ivar/set_ivar directly.  We cast to
// `objc 0.2`'s Object (ABI-compatible) to reuse its ivar accessors.

unsafe fn ivar_ref<'a, T: objc::Encode>(
    obj: &'a objc2::runtime::AnyObject,
    name: &str,
) -> &'a T {
    let obj_ptr = obj as *const objc2::runtime::AnyObject as *const Object;
    (*obj_ptr).get_ivar::<T>(name)
}

unsafe fn ivar_set<T: objc::Encode>(
    obj: &objc2::runtime::AnyObject,
    name: &str,
    val: T,
) {
    let obj_ptr = obj as *const objc2::runtime::AnyObject as *mut Object;
    (*obj_ptr).set_ivar::<T>(name, val);
}

/// Get IosWindow from an objc2 AnyObject (GPUITextInputView).
unsafe fn ios_window_from_obj2(this: &objc2::runtime::AnyObject) -> Option<&IosWindow> {
    let ptr: &*mut c_void = ivar_ref(this, GPUI_WINDOW_IVAR);
    if ptr.is_null() {
        None
    } else {
        Some(&*(*ptr as *const IosWindow))
    }
}

/// Convert an NSString (raw objc pointer) to a Rust String.
unsafe fn nsstring_to_rust(nsstr: *mut Object) -> String {
    if nsstr.is_null() {
        return String::new();
    }
    let utf8: *const i8 = msg_send![nsstr, UTF8String];
    if utf8.is_null() {
        return String::new();
    }
    std::ffi::CStr::from_ptr(utf8)
        .to_string_lossy()
        .into_owned()
}

/// Create a new NSString from a Rust &str (autoreleased).
unsafe fn rust_to_nsstring(s: &str) -> *mut Object {
    let cstr = std::ffi::CString::new(s).unwrap_or_default();
    let nsstr: *mut Object =
        msg_send![class!(NSString), stringWithUTF8String: cstr.as_ptr()];
    nsstr
}

/// Handle touch events from the GPUIMetalView
fn handle_touches(view: &mut Object, touches: *mut Object, event: *mut Object) {
    unsafe {
        // Get the window pointer from the view's ivar
        let window_ptr: *mut std::ffi::c_void = *view.get_ivar(GPUI_WINDOW_IVAR);
        if window_ptr.is_null() {
            log::warn!("GPUI iOS: Touch event but no window pointer set");
            return;
        }

        let window = &*(window_ptr as *const IosWindow);

        // Get all touches from the set
        let all_touches: *mut Object = msg_send![touches, allObjects];
        let count: usize = msg_send![all_touches, count];

        for i in 0..count {
            let touch: *mut Object = msg_send![all_touches, objectAtIndex: i];
            window.handle_touch(touch, event);
        }
    }
}

/// iOS Window backed by UIWindow + UIViewController.
/// Distance (logical px) the finger must travel before a touch
/// is promoted from a potential tap to a scroll gesture.
const SCROLL_SLOP: f32 = 8.0;

/// Tracks the current touch gesture state machine.
///
/// This distinguishes taps (short, stationary touches) from scroll gestures
/// (finger drags). The same pattern is used on Android.
#[derive(Clone, Copy, Debug)]
enum TouchState {
    /// No active touch.
    Idle,
    /// Finger is down but hasn't moved beyond the slop threshold.
    Pending { start_x: f32, start_y: f32 },
    /// Finger has moved beyond the threshold — we are scrolling.
    Scrolling { prev_x: f32, prev_y: f32 },
}

pub(crate) struct IosWindow {
    /// The UIWindow object
    window: *mut Object,
    /// The UIViewController
    view_controller: *mut Object,
    /// The Metal-backed UIView
    pub(super) view: *mut Object,
    /// The hidden text input view for keyboard input
    text_input_view: *mut Object,
    /// Current bounds in pixels
    bounds: Cell<Bounds<Pixels>>,
    /// Scale factor
    scale_factor: Cell<f32>,
    /// Input handler for text input
    input_handler: RefCell<Option<PlatformInputHandler>>,
    /// Callback for frame requests
    /// Note: pub(super) to allow ffi.rs to access this for the display link callback
    pub(super) request_frame_callback: RefCell<Option<Box<dyn FnMut(RequestFrameOptions)>>>,
    /// Callback for input events
    input_callback: RefCell<Option<Box<dyn FnMut(PlatformInput) -> DispatchEventResult>>>,
    /// Callback for active status changes
    active_status_callback: RefCell<Option<Box<dyn FnMut(bool)>>>,
    /// Callback for hover status changes (not really applicable on iOS)
    hover_status_callback: RefCell<Option<Box<dyn FnMut(bool)>>>,
    /// Callback for resize events
    resize_callback: RefCell<Option<Box<dyn FnMut(Size<Pixels>, f32)>>>,
    /// Callback for move events (not applicable on iOS)
    moved_callback: RefCell<Option<Box<dyn FnMut()>>>,
    /// Callback for should close
    should_close_callback: RefCell<Option<Box<dyn FnMut() -> bool>>>,
    /// Callback for hit test
    hit_test_callback: RefCell<Option<Box<dyn FnMut() -> Option<WindowControlArea>>>>,
    /// Callback for close
    close_callback: RefCell<Option<Box<dyn FnOnce()>>>,
    /// Callback for appearance changes
    appearance_changed_callback: RefCell<Option<Box<dyn FnMut()>>>,
    /// Current mouse position (from touch)
    mouse_position: Cell<Point<Pixels>>,
    /// Current modifiers
    modifiers: Cell<Modifiers>,
    /// Track if a touch is currently pressed
    touch_pressed: Cell<bool>,
    /// Touch gesture state machine — distinguishes taps from scroll drags.
    touch_state: Cell<TouchState>,
    /// Velocity tracker — records recent touch samples during drag gestures
    /// so we can compute the release velocity when the finger lifts.
    velocity_tracker: RefCell<VelocityTracker>,
    /// Momentum scroller — produces decelerating scroll deltas after a fling
    /// gesture, driven by the CADisplayLink frame callback.
    momentum_scroller: RefCell<MomentumScroller>,
    /// The wgpu renderer (Metal backend on iOS).
    /// Wrapped in a `Mutex<Option<…>>` so that `draw()` (called from the
    /// `request_frame` callback) can acquire a mutable reference without
    /// conflicting with the outer `&self` borrow.
    renderer: Mutex<Option<WgpuRenderer>>,
}

// Required for raw_window_handle
unsafe impl Send for IosWindow {}
unsafe impl Sync for IosWindow {}

impl IosWindow {
    pub fn new(handle: AnyWindowHandle, _params: WindowParams) -> anyhow::Result<Self> {
        // Create the window on the main screen
        let screen = IosDisplay::main();
        let screen_bounds = screen.bounds();
        let scale_factor = screen.scale();

        unsafe {
            // Create UIWindow
            let screen_obj: *mut Object = msg_send![class!(UIScreen), mainScreen];
            let screen_bounds_cg: core_graphics::geometry::CGRect = msg_send![screen_obj, bounds];
            let window: *mut Object = msg_send![class!(UIWindow), alloc];
            let window: *mut Object = msg_send![window, initWithFrame: screen_bounds_cg];

            // Create our custom UIViewController subclass that supports
            // dynamic `preferredStatusBarStyle` overrides.
            let vc_class = register_view_controller_class();
            let view_controller: *mut Object = msg_send![vc_class, alloc];
            let view_controller: *mut Object = msg_send![view_controller, init];

            // Create our custom Metal view using the registered class
            let metal_view_class = register_metal_view_class();
            let view: *mut Object = msg_send![metal_view_class, alloc];
            let view: *mut Object = msg_send![view, initWithFrame: screen_bounds_cg];

            // Configure the Metal layer — wgpu will use it for rendering but
            // we still need to set contentsScale so the drawable size is correct.
            let layer: *mut Object = msg_send![view, layer];
            let scale: core_graphics::base::CGFloat = msg_send![screen_obj, scale];
            let _: () = msg_send![layer, setContentsScale: scale];

            // Auto-resize the Metal view when the parent view changes size
            // (e.g. rotation). UIViewAutoresizingFlexibleWidth | UIViewAutoresizingFlexibleHeight
            let _: () = msg_send![view, setAutoresizingMask: 18_usize]; // 0x02 | 0x10

            // Enable user interaction on the Metal view for touch handling
            let _: () = msg_send![view, setUserInteractionEnabled: YES];
            let _: () = msg_send![view, setMultipleTouchEnabled: YES];

            // TODO: tap-to-dismiss temporarily disabled while testing UITextInput
            // copy/paste. Re-enable once confirmed working.
            //
            // let tap_recognizer: *mut Object = msg_send![class!(UITapGestureRecognizer), alloc];
            // let tap_recognizer: *mut Object = msg_send![
            //     tap_recognizer,
            //     initWithTarget: view
            //     action: sel!(handleTapToDismiss:)
            // ];
            // let _: () = msg_send![tap_recognizer, setCancelsTouchesInView: objc::runtime::NO];
            // let _: () = msg_send![view, addGestureRecognizer: tap_recognizer];

            // Create a plain UIView container (JFRootContainer) that will
            // be the view controller's view. The GPUIMetalView is added as
            // a child. This passthrough lets us transform the Metal view
            // for iOS-native push/pop transitions while keeping any native
            // UIKit overlays (search bar, blur, etc.) anchored in place —
            // they attach to the container (sibling of the Metal view)
            // rather than to the Metal view itself.
            let container_class = class!(UIView);
            let container: *mut Object = msg_send![container_class, alloc];
            let container: *mut Object = msg_send![container, initWithFrame: screen_bounds_cg];

            // BG_BASE (34, 37, 43) — matches jf-ui-kit theme. Prevents a
            // window-behind flash when the Metal view is transformed off
            // screen during a transition.
            let bg_color: *mut Object = msg_send![
                class!(UIColor),
                colorWithRed: (34.0_f64 / 255.0)
                       green: (37.0_f64 / 255.0)
                        blue: (43.0_f64 / 255.0)
                       alpha: 1.0_f64
            ];
            let _: () = msg_send![container, setBackgroundColor: bg_color];
            // UIViewAutoresizingFlexibleWidth | FlexibleHeight (must be set
            // explicitly since UIViewController only auto-applies this on
            // VC-created views, not views assigned via setView:).
            let _: () = msg_send![container, setAutoresizingMask: 18_usize];
            let _: () = msg_send![container, setClipsToBounds: YES];

            // Set the container as the view controller's view BEFORE
            // creating/attaching the Metal view so layout is well-defined.
            let _: () = msg_send![view_controller, setView: container];

            // Add the Metal view as a child of the container. It keeps its
            // FlexibleWidth|FlexibleHeight autoresizing so it fills the
            // container through rotations.
            let _: () = msg_send![container, addSubview: view];

            // Set the root view controller
            let _: () = msg_send![window, setRootViewController: view_controller];

            // Make the window visible
            let _: () = msg_send![window, makeKeyAndVisible];

            // Force layout so the Metal view's autoresized frame is
            // resolved synchronously before IosWindow::new returns.
            let _: () = msg_send![window, layoutIfNeeded];

            // Create a hidden text input view for keyboard handling.
            // Uses our custom GPUITextInputView which implements UIKeyInput
            // so iOS actually routes keyboard text to us.
            let text_input_class = register_text_input_view_class();
            let text_input_view: *mut Object = msg_send![text_input_class, alloc];
            let text_input_frame = core_graphics::geometry::CGRect {
                origin: core_graphics::geometry::CGPoint { x: 0.0, y: 0.0 },
                size: core_graphics::geometry::CGSize {
                    width: 1.0,
                    height: 1.0,
                },
            };
            let text_input_view: *mut Object =
                msg_send![text_input_view, initWithFrame: text_input_frame];
            let _: () = msg_send![text_input_view, setAlpha: 0.01_f64];
            let _: () = msg_send![text_input_view, setUserInteractionEnabled: YES];
            let _: () = msg_send![view, addSubview: text_input_view];

            // --- Initialise the wgpu renderer (Metal backend) ---------------
            let pixel_w = (screen_bounds_cg.size.width * scale) as i32;
            let pixel_h = (screen_bounds_cg.size.height * scale) as i32;

            let _handle = handle; // consumed but not stored
            let ios_window = Self {
                window,
                view_controller,
                view,
                text_input_view,
                bounds: Cell::new(screen_bounds),
                scale_factor: Cell::new(scale_factor),
                input_handler: RefCell::new(None),
                request_frame_callback: RefCell::new(None),
                input_callback: RefCell::new(None),
                active_status_callback: RefCell::new(None),
                hover_status_callback: RefCell::new(None),
                resize_callback: RefCell::new(None),
                moved_callback: RefCell::new(None),
                should_close_callback: RefCell::new(None),
                hit_test_callback: RefCell::new(None),
                close_callback: RefCell::new(None),
                appearance_changed_callback: RefCell::new(None),
                mouse_position: Cell::new(Point::default()),
                modifiers: Cell::new(Modifiers::default()),
                touch_pressed: Cell::new(false),
                touch_state: Cell::new(TouchState::Idle),
                velocity_tracker: RefCell::new(VelocityTracker::new()),
                momentum_scroller: RefCell::new(MomentumScroller::new()),
                renderer: Mutex::new(None),
            };

            // Create the wgpu renderer using the Metal backend.
            //
            // `gpui_wgpu::WgpuContext::instance()` only enables Vulkan+GL,
            // so we create our own wgpu instance with Metal enabled, build
            // a surface from the UIView's raw window handle, construct the
            // WgpuContext with that instance, and finally create the renderer.
            let config = WgpuSurfaceConfig {
                size: size(DevicePixels(pixel_w), DevicePixels(pixel_h)),
                transparent: false,
                preferred_present_mode: None,
            };

            // Provide a UIKit display handle so wgpu can create a Metal surface.
            // Without this, `create_surface_unsafe` fails with "No DisplayHandle".
            #[derive(Debug)]
            struct UiKitDisplay;
            impl raw_window_handle::HasDisplayHandle for UiKitDisplay {
                fn display_handle(
                    &self,
                ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError>
                {
                    Ok(unsafe {
                        raw_window_handle::DisplayHandle::borrow_raw(
                            raw_window_handle::RawDisplayHandle::UiKit(
                                raw_window_handle::UiKitDisplayHandle::new(),
                            ),
                        )
                    })
                }
            }
            let metal_instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::METAL,
                flags: wgpu::InstanceFlags::default(),
                backend_options: wgpu::BackendOptions::default(),
                memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
                display: Some(Box::new(UiKitDisplay)),
            });

            let raw_window = RawIosWindow {
                view: ios_window.view as *mut c_void,
            };

            // Build a temporary surface for WgpuContext initialisation
            // (adapter selection needs a surface to test compatibility).
            let window_handle = raw_window
                .window_handle()
                .expect("iOS window handle unavailable");

            let target = wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: None,
                raw_window_handle: window_handle.as_raw(),
            };

            let surface_result = metal_instance.create_surface_unsafe(target);
            match surface_result {
                Ok(surface) => match WgpuContext::new(metal_instance, &surface, None) {
                    Ok(context) => {
                        // Pre-populate gpu_context so WgpuRenderer::new()
                        // reuses our Metal-backed context (and its instance)
                        // instead of creating a Vulkan+GL one.
                        let gpu_context: GpuContext =
                            Rc::new(RefCell::new(Some(context)));
                        drop(surface); // no longer needed — new() creates its own

                        match WgpuRenderer::new(gpu_context, &raw_window, config, None) {
                            Ok(renderer) => {
                                log::info!("iOS wgpu renderer created (Metal)");
                                *ios_window.renderer.lock() = Some(renderer);
                            }
                            Err(e) => {
                                log::error!("Failed to create iOS wgpu renderer: {e:#}");
                            }
                        }
                    }
                    Err(e) => {
                        log::error!("Failed to create iOS WgpuContext: {e:#}");
                    }
                },
                Err(e) => {
                    log::error!("Failed to create iOS wgpu Metal surface: {e:#}");
                }
            }

            Ok(ios_window)
        }
    }

    /// Get the raw pointer to the UIViewController.
    pub fn view_controller_ptr(&self) -> *mut Object {
        self.view_controller
    }

    /// Get the raw pointer to the GPUIMetalView.
    pub fn metal_view_ptr(&self) -> *mut Object {
        self.view
    }

    /// Register this window with the FFI layer after it's been stored.
    /// This must be called after the window is placed at a stable address
    /// (e.g., in a Box or Arc).
    pub(crate) fn register_with_ffi(&self) {
        super::ffi::register_window(self as *const Self);

        // Set the window pointer on the view so touch events can find us,
        // and on the text input view so keyboard input can find us.
        unsafe {
            let window_ptr = self as *const Self as *mut std::ffi::c_void;
            (*self.view).set_ivar(GPUI_WINDOW_IVAR, window_ptr);
            (*self.text_input_view).set_ivar(GPUI_WINDOW_IVAR, window_ptr);
            log::info!(
                "GPUI iOS: Set window pointer {:p} on view {:p} and text input {:p}",
                window_ptr,
                self.view,
                self.text_input_view
            );
        }

        // Listen for keyboard show/hide so we can expose the keyboard height.
        self.register_keyboard_observers();
    }

    /// Register for keyboard show/hide notifications so we can track the
    /// keyboard height and allow the UI to shift content above the keyboard.
    pub(crate) fn register_keyboard_observers(&self) {
        unsafe {
            let notification_center: *mut Object =
                msg_send![class!(NSNotificationCenter), defaultCenter];

            // Helper to create an NSString from a Rust &str.
            fn make_nsstring(s: &str) -> *mut Object {
                let cls = class!(NSString);
                let bytes = s.as_ptr() as *const c_void;
                let len = s.len();
                unsafe {
                    let ns: *mut Object = msg_send![cls, alloc];
                    msg_send![ns, initWithBytes:bytes length:len encoding:4u64] // NSUTF8StringEncoding
                }
            }

            let show_name = make_nsstring("UIKeyboardWillShowNotification");
            let hide_name = make_nsstring("UIKeyboardWillHideNotification");

            // Block that fires when the keyboard appears — extracts the
            // end-frame height and stores it in the global atomic.
            let show_block = block::ConcreteBlock::new(move |notification: *mut Object| {
                if notification.is_null() {
                    return;
                }
                let user_info: *mut Object = msg_send![notification, userInfo];
                if user_info.is_null() {
                    return;
                }
                let frame_key = make_nsstring("UIKeyboardFrameEndUserInfoKey");
                let frame_value: *mut Object = msg_send![user_info, objectForKey: frame_key];
                if frame_value.is_null() {
                    return;
                }
                let frame: core_graphics::geometry::CGRect = msg_send![frame_value, CGRectValue];
                let height = frame.size.height as f32;
                log::info!("GPUI iOS: Keyboard will show, height={}", height);
                crate::set_keyboard_height(height);
            });
            let show_block = show_block.copy();

            let hide_block = block::ConcreteBlock::new(move |_notification: *mut Object| {
                log::info!("GPUI iOS: Keyboard will hide");
                crate::set_keyboard_height(0.0);
            });
            let hide_block = hide_block.copy();

            let _: *mut Object = msg_send![notification_center,
                addObserverForName: show_name
                object: std::ptr::null::<Object>()
                queue: std::ptr::null::<Object>()
                usingBlock: &*show_block
            ];
            let _: *mut Object = msg_send![notification_center,
                addObserverForName: hide_name
                object: std::ptr::null::<Object>()
                queue: std::ptr::null::<Object>()
                usingBlock: &*hide_block
            ];

            // Leak the blocks so they live for the app lifetime.
            std::mem::forget(show_block);
            std::mem::forget(hide_block);
        }
    }

    /// Handle a touch event from UIKit.
    ///
    /// Uses a state machine to distinguish **taps** from **drag gestures**:
    ///
    ///   DOWN  → record start position, enter "pending" (NO MouseDown yet)
    ///   MOVE  → if finger moved > threshold → switch to "scrolling",
    ///           emit `ScrollWheel` deltas (for scrollable containers) AND
    ///           `MouseMove` (for interactive canvas screens like Animations)
    ///   UP    → if still "pending" → emit `MouseDown` + `MouseUp` (tap)
    ///           if "scrolling"   → emit final `ScrollWheel` (Ended) +
    ///           `MouseUp` (so drag-to-throw works)
    ///
    /// MouseDown is **deferred** until finger-up so that starting a scroll
    /// near a button or tab doesn't accidentally trigger navigation.
    /// Interactive screens use `MouseMove` to track the finger during drags
    /// and `MouseUp` to detect the end of a throw/drag gesture.
    pub fn handle_touch(&self, touch: *mut Object, _event: *mut Object) {
        let position = touch_location_in_view(touch, self.view);
        let phase = touch_phase(touch);
        let tap_count = touch_tap_count(touch);
        let modifiers = self.modifiers.get();

        let logical_x: f32 = position.x.into();
        let logical_y: f32 = position.y.into();

        self.mouse_position.set(position);

        let mut ts = self.touch_state.get();

        let emit = |input: PlatformInput| {
            if let Some(callback) = self.input_callback.borrow_mut().as_mut() {
                callback(input);
            }
        };

        match phase {
            UITouchPhase::Began => {
                self.touch_pressed.set(true);
                // Cancel any active momentum fling — the user touched the
                // screen again, so inertia scrolling must stop immediately.
                self.momentum_scroller.borrow_mut().cancel();
                self.velocity_tracker.borrow_mut().reset();

                ts = TouchState::Pending {
                    start_x: logical_x,
                    start_y: logical_y,
                };
                // Do NOT emit MouseDown here — wait until we know whether
                // this is a tap or a scroll.  Emitting MouseDown immediately
                // causes accidental navigation when the user starts scrolling
                // near a button/tab.
                //
                // - Tap (finger lifts within slop) → emit MouseDown + MouseUp
                //   together in Ended phase.
                // - Scroll (finger exceeds slop) → emit only MouseMove +
                //   ScrollWheel, no MouseDown.
            }

            UITouchPhase::Moved => {
                // Record every move for velocity estimation.
                self.velocity_tracker
                    .borrow_mut()
                    .record(logical_x, logical_y);

                match ts {
                    TouchState::Pending { start_x, start_y } => {
                        let dx = logical_x - start_x;
                        let dy = logical_y - start_y;
                        let distance = (dx * dx + dy * dy).sqrt();

                        if distance > SCROLL_SLOP {
                            // Promote to scrolling — emit the first scroll
                            // delta from the start position.
                            ts = TouchState::Scrolling {
                                prev_x: logical_x,
                                prev_y: logical_y,
                            };
                            emit(PlatformInput::ScrollWheel(gpui::ScrollWheelEvent {
                                position,
                                delta: gpui::ScrollDelta::Pixels(gpui::point(
                                    gpui::px(dx),
                                    gpui::px(dy),
                                )),
                                modifiers,
                                touch_phase: gpui::TouchPhase::Started,
                            }));
                        }
                        // Always emit MouseMove so interactive screens can
                        // track finger position (e.g. drag line in Animations,
                        // gradient control in Shaders).
                        emit(PlatformInput::MouseMove(gpui::MouseMoveEvent {
                            position,
                            modifiers,
                            pressed_button: Some(gpui::MouseButton::Left),
                        }));
                    }
                    TouchState::Scrolling { prev_x, prev_y } => {
                        let dx = logical_x - prev_x;
                        let dy = logical_y - prev_y;
                        ts = TouchState::Scrolling {
                            prev_x: logical_x,
                            prev_y: logical_y,
                        };
                        // Scroll event for scrollable containers.
                        emit(PlatformInput::ScrollWheel(gpui::ScrollWheelEvent {
                            position,
                            delta: gpui::ScrollDelta::Pixels(gpui::point(
                                gpui::px(dx),
                                gpui::px(dy),
                            )),
                            modifiers,
                            touch_phase: gpui::TouchPhase::Moved,
                        }));
                        // MouseMove for interactive screens.
                        emit(PlatformInput::MouseMove(gpui::MouseMoveEvent {
                            position,
                            modifiers,
                            pressed_button: Some(gpui::MouseButton::Left),
                        }));
                    }
                    TouchState::Idle => {
                        // Spurious move without a preceding down — ignore.
                    }
                }
            }

            UITouchPhase::Ended | UITouchPhase::Cancelled => {
                self.touch_pressed.set(false);
                match ts {
                    TouchState::Pending { start_x, start_y } => {
                        // Finger lifted without exceeding slop → tap.
                        // Emit MouseDown + MouseUp together at the original
                        // down position so hit-testing matches the initial
                        // touch point.
                        self.velocity_tracker.borrow_mut().reset();
                        let tap_pos = gpui::point(gpui::px(start_x), gpui::px(start_y));
                        emit(PlatformInput::MouseDown(gpui::MouseDownEvent {
                            button: gpui::MouseButton::Left,
                            position: tap_pos,
                            modifiers,
                            click_count: tap_count as usize,
                            first_mouse: false,
                        }));
                        emit(PlatformInput::MouseUp(gpui::MouseUpEvent {
                            button: gpui::MouseButton::Left,
                            position: tap_pos,
                            modifiers,
                            click_count: tap_count as usize,
                        }));
                    }
                    TouchState::Scrolling { prev_x, prev_y } => {
                        // End the active touch-scroll gesture.
                        let dx = logical_x - prev_x;
                        let dy = logical_y - prev_y;
                        emit(PlatformInput::ScrollWheel(gpui::ScrollWheelEvent {
                            position,
                            delta: gpui::ScrollDelta::Pixels(gpui::point(
                                gpui::px(dx),
                                gpui::px(dy),
                            )),
                            modifiers,
                            touch_phase: gpui::TouchPhase::Ended,
                        }));
                        // Also emit MouseUp so interactive screens can
                        // detect the end of a drag (e.g. fling a ball).
                        emit(PlatformInput::MouseUp(gpui::MouseUpEvent {
                            button: gpui::MouseButton::Left,
                            position,
                            modifiers,
                            click_count: 1,
                        }));

                        // ── Start momentum / inertia scrolling ───────────
                        // Compute release velocity from recent touch samples
                        // and kick off the momentum scroller.  Subsequent
                        // frames will pump synthetic ScrollWheel events via
                        // `pump_momentum()` until velocity decays below the
                        // threshold.
                        let (vx, vy) = self.velocity_tracker.borrow().velocity();
                        self.velocity_tracker.borrow_mut().reset();
                        self.momentum_scroller
                            .borrow_mut()
                            .fling(vx, vy, logical_x, logical_y);
                    }
                    TouchState::Idle => {}
                }
                ts = TouchState::Idle;
            }

            UITouchPhase::Stationary => {
                // No change — ignore.
                return;
            }
        }

        self.touch_state.set(ts);
    }

    /// Query the safe area insets from the UIView.
    ///
    /// Returns `(top, bottom, left, right)` in logical points.
    /// These represent the areas occupied by system UI (status bar,
    /// home indicator, camera notch) that content should avoid.
    pub fn safe_area_insets(&self) -> (f32, f32, f32, f32) {
        if self.view.is_null() {
            return (0.0, 0.0, 0.0, 0.0);
        }
        unsafe {
            // UIEdgeInsets { top, left, bottom, right } — all CGFloat
            #[repr(C)]
            #[derive(Debug, Clone, Copy)]
            struct UIEdgeInsets {
                top: f64,
                left: f64,
                bottom: f64,
                right: f64,
            }

            let insets: UIEdgeInsets = msg_send![self.view, safeAreaInsets];
            (
                insets.top as f32,
                insets.bottom as f32,
                insets.left as f32,
                insets.right as f32,
            )
        }
    }

    /// Advance the momentum scroller by one frame and emit a synthetic
    /// `ScrollWheel` event if the fling is still active.
    ///
    /// Called from `gpui_ios_request_frame` on every CADisplayLink tick,
    /// **before** the GPUI render callback runs, so that the scroll delta
    /// is picked up during the current frame's layout/paint cycle.
    pub(crate) fn pump_momentum(&self) {
        let mut scroller = self.momentum_scroller.borrow_mut();
        if !scroller.is_active() {
            return;
        }

        if let Some(delta) = scroller.step() {
            let modifiers = self.modifiers.get();
            let position = gpui::point(gpui::px(delta.position_x), gpui::px(delta.position_y));
            let fling_ended = !scroller.is_active();

            if let Some(callback) = self.input_callback.borrow_mut().as_mut() {
                callback(PlatformInput::ScrollWheel(gpui::ScrollWheelEvent {
                    position,
                    delta: gpui::ScrollDelta::Pixels(gpui::point(
                        gpui::px(delta.dx),
                        gpui::px(delta.dy),
                    )),
                    modifiers,
                    touch_phase: gpui::TouchPhase::Moved,
                }));

                // If this was the last momentum frame, send Ended now.
                if fling_ended {
                    callback(PlatformInput::ScrollWheel(gpui::ScrollWheelEvent {
                        position,
                        delta: gpui::ScrollDelta::Pixels(gpui::point(gpui::px(0.0), gpui::px(0.0))),
                        modifiers,
                        touch_phase: gpui::TouchPhase::Ended,
                    }));
                }
            }
        } else {
            // Fling finished — emit one final Ended event so GPUI knows
            // the scroll gesture is truly complete.
            let position = gpui::point(
                gpui::px(scroller.position_x()),
                gpui::px(scroller.position_y()),
            );
            let modifiers = self.modifiers.get();
            if let Some(callback) = self.input_callback.borrow_mut().as_mut() {
                callback(PlatformInput::ScrollWheel(gpui::ScrollWheelEvent {
                    position,
                    delta: gpui::ScrollDelta::Pixels(gpui::point(gpui::px(0.0), gpui::px(0.0))),
                    modifiers,
                    touch_phase: gpui::TouchPhase::Ended,
                }));
            }
        }
    }

    /// Show the software keyboard with the specified keyboard type.
    ///
    /// The actual `becomeFirstResponder` call is deferred to the next run-loop
    /// iteration via `performSelector:withObject:afterDelay:` to avoid re-entering
    /// GPUI's event dispatch while an entity lease is active (UIKit's keyboard
    /// presentation can synchronously trigger layout callbacks).
    pub fn show_keyboard_with_type(&self, keyboard_type: crate::KeyboardType) {
        log::info!("GPUI iOS: Showing keyboard (type={:?})", keyboard_type);
        unsafe {
            use crate::KeyboardType;
            let kb_type: isize = match keyboard_type {
                KeyboardType::Default => 0,      // UIKeyboardTypeDefault
                KeyboardType::EmailAddress => 7, // UIKeyboardTypeEmailAddress
                KeyboardType::Phone => 5,        // UIKeyboardTypePhonePad
                KeyboardType::NumberPad => 4,    // UIKeyboardTypeNumberPad
                KeyboardType::URL => 3,          // UIKeyboardTypeURL
                KeyboardType::Decimal => 8,      // UIKeyboardTypeDecimalPad
            };
            log::info!(
                "GPUI iOS: text_input_view={:p}, setKeyboardType: {}",
                self.text_input_view,
                kb_type
            );
            if self.text_input_view.is_null() {
                log::error!("GPUI iOS: text_input_view is NULL!");
                return;
            }
            let _: () = msg_send![self.text_input_view, setKeyboardType: kb_type];
            log::info!("GPUI iOS: setAutocorrectionType");
            let _: () = msg_send![self.text_input_view, setAutocorrectionType: 1_isize];
            log::info!("GPUI iOS: setAutocapitalizationType");
            let _: () = msg_send![self.text_input_view, setAutocapitalizationType: 0_isize];
            log::info!("GPUI iOS: scheduling becomeFirstResponder");

            // Defer becomeFirstResponder to the next run-loop iteration.
            let _: () = msg_send![self.text_input_view,
                performSelector: sel!(becomeFirstResponder)
                withObject: ptr::null::<Object>()
                afterDelay: 0.0_f64
            ];
            log::info!("GPUI iOS: show_keyboard_with_type done");
        }
    }

    /// Hide the software keyboard.
    ///
    /// Deferred to the next run-loop iteration (like `show_keyboard_with_type`)
    /// to avoid re-entering GPUI event dispatch.
    pub fn hide_keyboard(&self) {
        log::info!("GPUI iOS: Hiding keyboard");
        unsafe {
            let _: () = msg_send![self.text_input_view,
                performSelector: sel!(resignFirstResponder)
                withObject: ptr::null::<Object>()
                afterDelay: 0.0_f64
            ];
        }
    }

    /// Handle text input from the software keyboard
    pub fn handle_text_input(&self, text: *mut Object) {
        if text.is_null() {
            return;
        }

        unsafe {
            // Convert NSString to Rust String
            let utf8: *const i8 = msg_send![text, UTF8String];
            if utf8.is_null() {
                return;
            }

            let text_str = std::ffi::CStr::from_ptr(utf8)
                .to_string_lossy()
                .into_owned();

            log::info!("GPUI iOS: Text input: {:?}", text_str);

            // Newline from the Return key — dispatch as an Enter key event
            // instead of text input. GPUI's text system panics on newlines
            // passed through replace_text_in_range / the layout engine.
            if text_str == "\n" {
                let keystroke = gpui::Keystroke {
                    modifiers: Modifiers::default(),
                    key: "enter".to_string(),
                    key_char: None,
                };
                let event = PlatformInput::KeyDown(gpui::KeyDownEvent {
                    keystroke,
                    is_held: false,
                    prefer_character_input: false,
                });
                if let Some(callback) = self.input_callback.borrow_mut().as_mut() {
                    callback(event);
                }
                return;
            }

            // Try the global text input callback (for our TextInput components).
            // The text is captured in PENDING_TEXT regardless of whether we also
            // send key events below.
            let dispatched = crate::dispatch_text_input(&text_str);

            // Try the input handler (for GPUI's built-in text fields)
            if !dispatched {
                if let Some(handler) = self.input_handler.borrow_mut().as_mut() {
                    handler.replace_text_in_range(None, &text_str);
                    return;
                }
            }

            // Send key events through GPUI's input callback.
            // Even if dispatch_text_input captured the text, we still send key
            // events so GPUI triggers a re-render cycle (which runs
            // drain_pending_text and updates the UI).
            for c in text_str.chars() {
                let keystroke = gpui::Keystroke {
                    modifiers: Modifiers::default(),
                    key: c.to_string(),
                    key_char: Some(c.to_string()),
                };

                let event = PlatformInput::KeyDown(gpui::KeyDownEvent {
                    keystroke,
                    is_held: false,
                    prefer_character_input: true,
                });

                if let Some(callback) = self.input_callback.borrow_mut().as_mut() {
                    callback(event);
                }
            }
        }
    }

    /// Handle the delete-backward action from the software keyboard.
    ///
    /// This is called by the `GPUITextInputView` when the user taps the
    /// backspace key.  We dispatch a special sentinel ("\x08") through the
    /// global text input callback so the active TextInput component can
    /// remove the last character.
    pub fn handle_delete_backward(&self) {
        log::info!("GPUI iOS: deleteBackward");

        // Try the global callback first (backspace = "\x08")
        crate::dispatch_text_input("\x08");

        // Always send a Backspace KeyDown event through GPUI to trigger
        // a re-render cycle (which runs drain_pending_text).
        let keystroke = gpui::Keystroke {
            modifiers: Modifiers::default(),
            key: "backspace".to_string(),
            key_char: None,
        };
        let event = PlatformInput::KeyDown(gpui::KeyDownEvent {
            keystroke,
            is_held: false,
            prefer_character_input: false,
        });
        if let Some(callback) = self.input_callback.borrow_mut().as_mut() {
            callback(event);
        }
    }

    /// Handle a key event from an external keyboard
    pub fn handle_key_event(&self, key_code: u32, modifier_flags: u32, is_key_down: bool) {
        use super::text_input::{
            key_code_to_key_down, key_code_to_key_up, key_code_to_string,
            modifier_flags_to_modifiers,
        };

        let key = key_code_to_string(key_code);
        let modifiers = modifier_flags_to_modifiers(modifier_flags);

        log::info!(
            "GPUI iOS: Key event - key: {:?}, modifiers: {:?}, down: {}",
            key,
            modifiers,
            is_key_down
        );

        // On key-down, dispatch cursor-movement control codes through the
        // global text input callback so TextField-based components receive them.
        if is_key_down {
            match key_code {
                0x50 => {
                    crate::dispatch_text_input("\x1b[D");
                } // Left arrow
                0x4F => {
                    crate::dispatch_text_input("\x1b[C");
                } // Right arrow
                0x4A => {
                    crate::dispatch_text_input("\x1b[H");
                } // Home
                0x4D => {
                    crate::dispatch_text_input("\x1b[F");
                } // End
                _ => {}
            }
        }

        let event = if is_key_down {
            key_code_to_key_down(key_code, modifier_flags)
        } else {
            key_code_to_key_up(key_code, modifier_flags)
        };

        if let Some(callback) = self.input_callback.borrow_mut().as_mut() {
            callback(event);
        }
    }

    /// Notify the window of active status changes (foreground/background).
    ///
    /// This is called by the FFI layer when the app transitions between
    /// foreground and background states.
    pub fn notify_active_status_change(&self, is_active: bool) {
        log::info!("GPUI iOS: Window active status changed to: {}", is_active);

        if let Some(callback) = self.active_status_callback.borrow_mut().as_mut() {
            callback(is_active);
        }
    }

    /// Handle a layout change (e.g. rotation, split-screen resize).
    ///
    /// Called from `viewDidLayoutSubviews` on the GPUIViewController.
    /// Queries the current UIView bounds, updates the stored bounds/scale,
    /// reconfigures the Metal layer + wgpu surface, and fires the resize callback.
    pub fn handle_layout_change(&self) {
        unsafe {
            // Safety belt: ensure the Metal view's autoresized frame is
            // resolved before we read bounds. In practice UIKit runs
            // autoresize synchronously during the superview's layout pass,
            // but this guarantees it on unusual call paths.
            let _: () = msg_send![self.view, layoutIfNeeded];
            let view_bounds: core_graphics::geometry::CGRect = msg_send![self.view, bounds];
            let screen: *mut Object = msg_send![class!(UIScreen), mainScreen];
            let scale: core_graphics::base::CGFloat = msg_send![screen, scale];

            let new_w = view_bounds.size.width as f32;
            let new_h = view_bounds.size.height as f32;
            let new_scale = scale as f32;

            let old_bounds = self.bounds.get();
            let old_scale = self.scale_factor.get();

            let new_size = size(px(new_w), px(new_h));

            // Only process if something actually changed.
            if old_bounds.size == new_size && (old_scale - new_scale).abs() < 0.01 {
                return;
            }

            log::info!(
                "GPUI iOS: Layout changed — {:?} @{:.1}x → {:?} @{:.1}x",
                old_bounds.size,
                old_scale,
                new_size,
                new_scale,
            );

            // Update stored bounds (in logical pixels, matching GPUI convention).
            let new_bounds = Bounds {
                origin: Default::default(),
                size: new_size,
            };
            self.bounds.set(new_bounds);
            self.scale_factor.set(new_scale);

            // Update the Metal layer's contentsScale so the drawable has the
            // correct pixel dimensions.
            let layer: *mut Object = msg_send![self.view, layer];
            let _: () = msg_send![layer, setContentsScale: scale];

            // Update the wgpu renderer's surface configuration.
            let pixel_w = (new_w * new_scale) as i32;
            let pixel_h = (new_h * new_scale) as i32;
            {
                let mut guard = self.renderer.lock();
                if let Some(renderer) = guard.as_mut() {
                    renderer
                        .update_drawable_size(size(DevicePixels(pixel_w), DevicePixels(pixel_h)));
                }
            }

            // Fire the resize callback so GPUI re-layouts at the new size.
            let cb = self.resize_callback.borrow_mut().take();
            if let Some(mut cb) = cb {
                cb(new_size, new_scale);
                // Restore the callback for future resize events.
                let mut slot = self.resize_callback.borrow_mut();
                if slot.is_none() {
                    *slot = Some(cb);
                }
            }
        }
    }
}

impl HasWindowHandle for IosWindow {
    fn window_handle(
        &self,
    ) -> std::result::Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError>
    {
        let view = NonNull::new(self.view as *mut c_void)
            .ok_or(raw_window_handle::HandleError::Unavailable)?;
        let handle = UiKitWindowHandle::new(view);
        Ok(unsafe { raw_window_handle::WindowHandle::borrow_raw(handle.into()) })
    }
}

impl HasDisplayHandle for IosWindow {
    fn display_handle(
        &self,
    ) -> std::result::Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError>
    {
        let handle = UiKitDisplayHandle::new();
        Ok(unsafe { raw_window_handle::DisplayHandle::borrow_raw(handle.into()) })
    }
}

impl PlatformWindow for IosWindow {
    fn bounds(&self) -> Bounds<Pixels> {
        self.bounds.get()
    }

    fn is_maximized(&self) -> bool {
        true // iOS windows are always "maximized"
    }

    fn window_bounds(&self) -> WindowBounds {
        WindowBounds::Fullscreen(self.bounds.get())
    }

    fn content_size(&self) -> Size<Pixels> {
        self.bounds.get().size
    }

    fn resize(&mut self, _size: Size<Pixels>) {
        // iOS windows cannot be resized programmatically
    }

    fn scale_factor(&self) -> f32 {
        self.scale_factor.get()
    }

    fn appearance(&self) -> WindowAppearance {
        unsafe {
            let trait_collection: *mut Object = msg_send![self.view, traitCollection];
            let style: i64 = msg_send![trait_collection, userInterfaceStyle];
            match style {
                2 => WindowAppearance::Dark,
                _ => WindowAppearance::Light,
            }
        }
    }

    fn display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        Some(Rc::new(IosDisplay::main()))
    }

    fn mouse_position(&self) -> Point<Pixels> {
        self.mouse_position.get()
    }

    fn modifiers(&self) -> Modifiers {
        self.modifiers.get()
    }

    fn capslock(&self) -> Capslock {
        // Would need to check UIKeyModifierFlags
        Capslock { on: false }
    }

    fn set_input_handler(&mut self, input_handler: PlatformInputHandler) {
        *self.input_handler.borrow_mut() = Some(input_handler);
    }

    fn take_input_handler(&mut self) -> Option<PlatformInputHandler> {
        self.input_handler.borrow_mut().take()
    }

    fn prompt(
        &self,
        _level: PromptLevel,
        msg: &str,
        detail: Option<&str>,
        answers: &[PromptButton],
    ) -> Option<futures::channel::oneshot::Receiver<usize>> {
        // Would use UIAlertController
        let (_tx, rx) = futures::channel::oneshot::channel();

        unsafe {
            // Create UIAlertController
            let title = msg;
            let message = detail.unwrap_or("");

            let alert_style: i64 = 1; // UIAlertControllerStyleAlert

            let title_str: *mut Object =
                msg_send![class!(NSString), stringWithUTF8String: title.as_ptr()];
            let message_str: *mut Object =
                msg_send![class!(NSString), stringWithUTF8String: message.as_ptr()];

            let alert: *mut Object = msg_send![
                class!(UIAlertController),
                alertControllerWithTitle: title_str
                message: message_str
                preferredStyle: alert_style
            ];

            // Add buttons
            for (_index, button) in answers.iter().enumerate() {
                let button_title: *mut Object = msg_send![
                    class!(NSString),
                    stringWithUTF8String: button.label().as_str().as_ptr()
                ];

                let action_style: i64 = if button.is_cancel() { 1 } else { 0 }; // UIAlertActionStyleCancel or Default

                // Note: In production, this would need a block that calls tx.send(index)
                let action: *mut Object = msg_send![
                    class!(UIAlertAction),
                    actionWithTitle: button_title
                    style: action_style
                    handler: ptr::null::<Object>()
                ];

                let _: () = msg_send![alert, addAction: action];
            }

            // Present the alert
            let _: () = msg_send![
                self.view_controller,
                presentViewController: alert
                animated: YES
                completion: ptr::null::<Object>()
            ];
        }

        Some(rx)
    }

    fn activate(&self) {
        unsafe {
            let _: () = msg_send![self.window, makeKeyAndVisible];
        }
    }

    fn is_active(&self) -> bool {
        unsafe {
            let app: *mut Object = msg_send![class!(UIApplication), sharedApplication];
            let key_window: *mut Object = msg_send![app, keyWindow];
            self.window == key_window
        }
    }

    fn is_hovered(&self) -> bool {
        // Hover isn't really applicable on iOS
        false
    }

    fn set_title(&mut self, _title: &str) {
        // iOS apps don't have window titles
    }

    fn background_appearance(&self) -> WindowBackgroundAppearance {
        WindowBackgroundAppearance::Opaque
    }

    fn set_background_appearance(&self, _background_appearance: WindowBackgroundAppearance) {
        // Could adjust view background color
    }

    fn minimize(&self) {
        // iOS apps cannot be minimized
    }

    fn zoom(&self) {
        // iOS apps cannot be zoomed
    }

    fn toggle_fullscreen(&self) {
        // iOS apps are always fullscreen
    }

    fn is_fullscreen(&self) -> bool {
        true
    }

    fn on_request_frame(&self, callback: Box<dyn FnMut(RequestFrameOptions)>) {
        *self.request_frame_callback.borrow_mut() = Some(callback);
    }

    fn on_input(&self, callback: Box<dyn FnMut(PlatformInput) -> DispatchEventResult>) {
        *self.input_callback.borrow_mut() = Some(callback);
    }

    fn on_active_status_change(&self, callback: Box<dyn FnMut(bool)>) {
        *self.active_status_callback.borrow_mut() = Some(callback);
    }

    fn on_hover_status_change(&self, callback: Box<dyn FnMut(bool)>) {
        *self.hover_status_callback.borrow_mut() = Some(callback);
    }

    fn on_resize(&self, callback: Box<dyn FnMut(Size<Pixels>, f32)>) {
        *self.resize_callback.borrow_mut() = Some(callback);
    }

    fn on_moved(&self, callback: Box<dyn FnMut()>) {
        *self.moved_callback.borrow_mut() = Some(callback);
    }

    fn on_should_close(&self, callback: Box<dyn FnMut() -> bool>) {
        *self.should_close_callback.borrow_mut() = Some(callback);
    }

    fn on_hit_test_window_control(&self, callback: Box<dyn FnMut() -> Option<WindowControlArea>>) {
        *self.hit_test_callback.borrow_mut() = Some(callback);
    }

    fn on_close(&self, callback: Box<dyn FnOnce()>) {
        *self.close_callback.borrow_mut() = Some(callback);
    }

    fn on_appearance_changed(&self, callback: Box<dyn FnMut()>) {
        *self.appearance_changed_callback.borrow_mut() = Some(callback);
    }

    fn draw(&self, scene: &Scene) {
        let mut guard = self.renderer.lock();
        if let Some(renderer) = guard.as_mut() {
            renderer.draw(scene);
        } else {
            log::trace!("GPUI iOS: draw called but no renderer available");
        }
    }

    fn sprite_atlas(&self) -> Arc<dyn PlatformAtlas> {
        let guard = self.renderer.lock();
        if let Some(renderer) = guard.as_ref() {
            renderer.sprite_atlas().clone()
        } else {
            // Fallback: return a dummy atlas so GPUI doesn't panic before
            // the renderer is initialised.
            Arc::new(FallbackAtlas::new())
        }
    }

    fn is_subpixel_rendering_supported(&self) -> bool {
        let guard = self.renderer.lock();
        guard
            .as_ref()
            .map(|r| r.supports_dual_source_blending())
            .unwrap_or(false)
    }

    fn gpu_specs(&self) -> Option<GpuSpecs> {
        let guard = self.renderer.lock();
        guard.as_ref().map(|r| r.gpu_specs())
    }

    fn update_ime_position(&self, _bounds: Bounds<Pixels>) {
        // iOS handles IME positioning automatically
    }
}

// ── Fallback atlas ────────────────────────────────────────────────────────────

/// A minimal fallback `PlatformAtlas` used until a real Blade/Metal renderer is
/// wired up.  It records tiles in memory but does not upload texture data to the
/// GPU — just enough to satisfy GPUI's atlas queries without panicking.
struct FallbackAtlas {
    state: Mutex<FallbackAtlasState>,
}

struct FallbackAtlasState {
    next_id: u32,
    tiles: HashMap<AtlasKey, AtlasTile>,
}

impl FallbackAtlas {
    fn new() -> Self {
        Self {
            state: Mutex::new(FallbackAtlasState {
                next_id: 1,
                tiles: HashMap::new(),
            }),
        }
    }
}

impl PlatformAtlas for FallbackAtlas {
    fn get_or_insert_with<'a>(
        &self,
        key: &AtlasKey,
        build: &mut dyn FnMut() -> anyhow::Result<
            Option<(Size<DevicePixels>, std::borrow::Cow<'a, [u8]>)>,
        >,
    ) -> anyhow::Result<Option<AtlasTile>> {
        let mut state = self.state.lock();

        if let Some(tile) = state.tiles.get(key) {
            return Ok(Some(tile.clone()));
        }

        let data = build()?;
        if let Some((size, _pixels)) = data {
            let id = state.next_id;
            state.next_id += 1;

            let tile = AtlasTile {
                texture_id: AtlasTextureId {
                    index: 0,
                    kind: AtlasTextureKind::Monochrome,
                },
                tile_id: TileId(id),
                padding: 0,
                bounds: Bounds {
                    origin: point(DevicePixels(0), DevicePixels(0)),
                    size,
                },
            };

            state.tiles.insert(key.clone(), tile.clone());
            Ok(Some(tile))
        } else {
            Ok(None)
        }
    }

    fn remove(&self, key: &AtlasKey) {
        self.state.lock().tiles.remove(key);
    }
}
