// Adapted from @reui/c-dropdown-menu-1 and shadcn base-nova.
// Keep native form values and change events for Morpheus's existing controllers.
import { Menu } from '@base-ui/react/menu'
import { Check, ChevronDown } from 'lucide-react'
import { useLayoutEffect, useRef, useState, type SelectHTMLAttributes } from 'react'
import { createRoot } from 'react-dom/client'
import './reui-dropdown.css'

type Choice = { value: string; label: string; disabled: boolean }
const labels: Record<string, string> = {
  robot: 'Robot',
  rate: 'Playback speed',
  'vision-robot': 'Robot',
  prop: 'Target object',
  distractor: 'Second object',
  'third-prop': 'Third object',
  axis: 'Source up',
  files: 'Capture',
  inbox: 'Inbox file',
  item: 'Object',
  target: 'Destination',
  pickup: 'Pickup object',
  bowl: 'Bowl',
}
function read(native: HTMLSelectElement) {
  const title =
    native.getAttribute('aria-label') ||
    native.labels?.[0]?.firstChild?.textContent?.trim() ||
    labels[native.id] ||
    native.closest('label')?.firstChild?.textContent?.trim() ||
    'Choose an option'
  return {
    title,
    value: native.value,
    disabled: native.disabled,
    choices: Array.from(native.options, (o) => ({
      label: o.label,
      value: o.value,
      disabled: o.disabled,
    })),
  }
}
type Props = {
  title: string
  choices: Choice[]
  value: string
  disabled: boolean
  change: (value: string) => void
}
function Dropdown({ title, choices, value, disabled, change }: Props) {
  const selected = choices.find((o) => o.value === value)
  return (
    <Menu.Root modal={false}>
      <Menu.Trigger
        type="button"
        className="mor-menu"
        aria-label={title}
        aria-description={selected?.label}
        disabled={disabled || !choices.length}
      >
        <span>{selected?.label || (choices.length ? 'Select…' : 'No options')}</span>
        <ChevronDown size={15} aria-hidden />
      </Menu.Trigger>
      <Menu.Portal>
        <Menu.Positioner sideOffset={5} align="start" className="mor-position">
          <Menu.Popup className="mor-popup" aria-label={title}>
            <Menu.Group>
              <Menu.GroupLabel className="mor-title">{title}</Menu.GroupLabel>
              <Menu.Separator className="mor-sep" />
              <Menu.RadioGroup value={value} onValueChange={(v) => change(String(v))}>
                {choices.map((o, i) => (
                  <Menu.RadioItem
                    key={o.value + '-' + i}
                    value={o.value}
                    label={o.label}
                    disabled={o.disabled}
                    className="mor-choice"
                    closeOnClick
                  >
                    <span>{o.label}</span>
                    <Menu.RadioItemIndicator>
                      <Check size={15} />
                    </Menu.RadioItemIndicator>
                  </Menu.RadioItem>
                ))}
              </Menu.RadioGroup>
            </Menu.Group>
          </Menu.Popup>
        </Menu.Positioner>
      </Menu.Portal>
    </Menu.Root>
  )
}
function choose(el: HTMLSelectElement, v: string) {
  el.value = v
  el.dispatchEvent(new Event('change', { bubbles: true }))
}
export function ReuiSelect(props: SelectHTMLAttributes<HTMLSelectElement>) {
  const ref = useRef<HTMLSelectElement>(null)
  const [data, setData] = useState<ReturnType<typeof read>>()
  useLayoutEffect(() => {
    const next = read(ref.current!)
    setData((old) => (JSON.stringify(old) === JSON.stringify(next) ? old : next))
  }, [props.children, props.value, props.disabled])
  return (
    <>
      <select
        {...props}
        ref={ref}
        aria-hidden="true"
        tabIndex={-1}
        onFocus={(e) => {
          const trigger = e.currentTarget.nextElementSibling
          if (trigger instanceof HTMLButtonElement) trigger.focus()
        }}
        className="mor-native"
      />
      {data && <Dropdown {...data} change={(v) => choose(ref.current!, v)} />}
    </>
  )
}

// Capture uses plain DOM controls, so preserve its imperative option updates.
export function installCaptureMenus() {
  const refreshers = Array.from(document.querySelectorAll('select'), (select) => {
    const mount = document.createElement('span')
    mount.className = 'mor-mount'
    select.after(mount)
    const root = createRoot(mount)
    select.hidden = true
    select.classList.add('mor-native')
    let previous = ''
    const sync = () => {
      const props = read(select)
      const key = JSON.stringify(props)
      if (previous === key) return
      previous = key
      root.render(
        <Dropdown
          {...props}
          change={(v) => {
            choose(select, v)
            sync()
          }}
        />,
      )
    }
    new MutationObserver(sync).observe(select, {
      childList: true,
      subtree: true,
      attributes: true,
      characterData: true,
    })
    select.addEventListener('change', sync)
    sync()
    return sync
  })
  return () => refreshers.forEach((refresh) => refresh())
}
